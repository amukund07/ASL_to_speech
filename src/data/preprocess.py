from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

RAW_FEATURE_DIM = 156
HAND_A_SLICE = slice(0, 63)
HAND_B_SLICE = slice(63, 126)
POSE_SLICE = slice(126, 147)
WRIST_A_SLICE = slice(147, 150)
WRIST_B_SLICE = slice(150, 153)
HAND_A_FLAG = 153
HAND_B_FLAG = 154
POSE_FLAG = 155
COORD_END = 153


@dataclass
class PreprocessConfig:
    target_frames: int = 32
    pad_frames: int = 2
    max_gap: int = 3
    include_velocity: bool = True
    feature_dim: int = 309


def trim_active_span(clip: np.ndarray, pad_frames: int = 2) -> np.ndarray:
    """Keep frames from first to last detected hand, padded and clipped to bounds."""
    hand_present = (clip[:, HAND_A_FLAG] > 0.5) | (clip[:, HAND_B_FLAG] > 0.5)
    indices = np.flatnonzero(hand_present)
    if indices.size == 0:
        return clip[:0]
    start = max(0, int(indices[0]) - pad_frames)
    end = min(clip.shape[0], int(indices[-1]) + pad_frames + 1)
    return clip[start:end]


def _motion_energy(coords: np.ndarray, flags: np.ndarray) -> float:
    valid = (flags[:-1] > 0.5) & (flags[1:] > 0.5)
    if not np.any(valid):
        return 0.0
    diffs = np.linalg.norm(coords[1:] - coords[:-1], axis=1)
    return float(diffs[valid].sum())


def canonicalize_dominant_hand(clip: np.ndarray) -> np.ndarray:
    """Place the more active hand in slot A and the other in slot B."""
    if clip.shape[0] == 0:
        return clip
    count_a = float((clip[:, HAND_A_FLAG] > 0.5).sum())
    count_b = float((clip[:, HAND_B_FLAG] > 0.5).sum())

    swap = count_b > count_a
    if count_b == count_a:
        motion_a = _motion_energy(clip[:, HAND_A_SLICE], clip[:, HAND_A_FLAG])
        motion_b = _motion_energy(clip[:, HAND_B_SLICE], clip[:, HAND_B_FLAG])
        swap = motion_b > motion_a

    if not swap:
        return clip

    out = clip.copy()
    out[:, HAND_A_SLICE], out[:, HAND_B_SLICE] = clip[:, HAND_B_SLICE], clip[:, HAND_A_SLICE]
    out[:, WRIST_A_SLICE], out[:, WRIST_B_SLICE] = clip[:, WRIST_B_SLICE], clip[:, WRIST_A_SLICE]
    out[:, HAND_A_FLAG], out[:, HAND_B_FLAG] = clip[:, HAND_B_FLAG], clip[:, HAND_A_FLAG]
    return out


def _interp_short_gaps_for_hand(
    out: np.ndarray,
    block_slices: tuple[slice, ...],
    flag_idx: int,
    max_gap: int,
) -> None:
    if max_gap <= 0 or out.shape[0] < 3:
        return
    present = np.flatnonzero(out[:, flag_idx] > 0.5)
    if present.size < 2:
        return

    for left, right in zip(present[:-1], present[1:]):
        gap = int(right - left - 1)
        if 0 < gap <= max_gap:
            alphas = np.linspace(0.0, 1.0, gap + 2, dtype=np.float32)[1:-1, None]
            for sl in block_slices:
                out[left + 1 : right, sl] = (1.0 - alphas) * out[left, sl] + alphas * out[right, sl]
            out[left + 1 : right, flag_idx] = 1.0


def interpolate_short_gaps(clip: np.ndarray, max_gap: int = 3) -> np.ndarray:
    """Linearly fill interior missing-hand gaps up to max_gap frames."""
    if clip.shape[0] == 0:
        return clip
    out = clip.copy()
    _interp_short_gaps_for_hand(out, (HAND_A_SLICE, WRIST_A_SLICE), HAND_A_FLAG, max_gap)
    _interp_short_gaps_for_hand(out, (HAND_B_SLICE, WRIST_B_SLICE), HAND_B_FLAG, max_gap)
    return out


def resample_clip(clip: np.ndarray, target_frames: int) -> np.ndarray:
    """Resample (T_in, 156) to (target_frames, 156): linear for coords, nearest for flags."""
    t_in = clip.shape[0]
    if t_in == 0:
        return np.zeros((target_frames, RAW_FEATURE_DIM), dtype=np.float32)
    if t_in == 1:
        return np.repeat(clip, target_frames, axis=0).astype(np.float32, copy=False)
    if t_in == target_frames:
        return clip.astype(np.float32, copy=False)

    src_x = np.arange(t_in, dtype=np.float32)
    dst_x = np.linspace(0, t_in - 1, target_frames, dtype=np.float32)

    out = np.empty((target_frames, RAW_FEATURE_DIM), dtype=np.float32)
    for col in range(COORD_END):
        out[:, col] = np.interp(dst_x, src_x, clip[:, col])

    nearest_idx = np.rint(dst_x).astype(np.int64)
    out[:, COORD_END:] = clip[nearest_idx, COORD_END:]
    return out


def compute_velocity(clip: np.ndarray) -> np.ndarray:
    """Compute frame-to-frame differences for coords, masked where either frame is missing."""
    vel = np.zeros((clip.shape[0], COORD_END), dtype=np.float32)
    if clip.shape[0] < 2:
        return vel

    vel[1:] = clip[1:, :COORD_END] - clip[:-1, :COORD_END]

    valid_a = (clip[:-1, HAND_A_FLAG] > 0.5) & (clip[1:, HAND_A_FLAG] > 0.5)
    valid_b = (clip[:-1, HAND_B_FLAG] > 0.5) & (clip[1:, HAND_B_FLAG] > 0.5)
    valid_p = (clip[:-1, POSE_FLAG] > 0.5) & (clip[1:, POSE_FLAG] > 0.5)

    vel[1:, HAND_A_SLICE] *= valid_a[:, None]
    vel[1:, WRIST_A_SLICE] *= valid_a[:, None]
    vel[1:, HAND_B_SLICE] *= valid_b[:, None]
    vel[1:, WRIST_B_SLICE] *= valid_b[:, None]
    vel[1:, POSE_SLICE] *= valid_p[:, None]
    return vel


def preprocess(
    clip: np.ndarray,
    cfg: PreprocessConfig | None = None,
    augment_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> torch.Tensor:
    """Preprocess a raw (T_raw, 156) landmark clip into a float32 tensor (T, F)."""
    if cfg is None:
        cfg = PreprocessConfig()

    arr = np.asarray(clip, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != RAW_FEATURE_DIM:
        raise ValueError(f"Expected shape (T, {RAW_FEATURE_DIM}), got {arr.shape}")

    arr = trim_active_span(arr, pad_frames=cfg.pad_frames)
    arr = canonicalize_dominant_hand(arr)
    arr = interpolate_short_gaps(arr, max_gap=cfg.max_gap)

    if arr.shape[0] == 0:
        return torch.zeros((cfg.target_frames, cfg.feature_dim), dtype=torch.float32)

    if augment_fn is not None:
        arr = augment_fn(arr)

    arr = resample_clip(arr, cfg.target_frames)

    if cfg.include_velocity:
        vel = compute_velocity(arr)
        features = np.concatenate([arr, vel], axis=1)
    else:
        features = arr

    if features.shape[1] != cfg.feature_dim:
        raise ValueError(
            f"Feature dim mismatch: produced {features.shape[1]}, expected {cfg.feature_dim}"
        )
    return torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
