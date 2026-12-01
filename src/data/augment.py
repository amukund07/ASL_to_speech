from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.preprocess import (
    COORD_END,
    HAND_A_FLAG,
    HAND_A_SLICE,
    HAND_B_FLAG,
    HAND_B_SLICE,
    POSE_FLAG,
    POSE_SLICE,
    WRIST_A_SLICE,
    WRIST_B_SLICE,
    resample_clip,
)


@dataclass
class AugmentConfig:
    enabled: bool = True
    rot_deg: float = 15.0
    rot_prob: float = 0.5
    scale_jitter: float = 0.1
    scale_prob: float = 0.5
    noise_std: float = 0.01
    noise_prob: float = 0.5
    speed_jitter: float = 0.15
    speed_prob: float = 0.5
    frame_drop_prob: float = 0.08
    min_frames: int = 4
    swap_mirror_prob: float = 0.25
    hand_zero_prob: float = 0.15
    hand_zero_max_frames: int = 3


class LandmarkAugmenter:
    """Train-only spatial and temporal augmentations on (T, 156) landmark clips."""

    def __init__(self, cfg: AugmentConfig | None = None) -> None:
        self.cfg = cfg or AugmentConfig()

    def __call__(self, clip: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        if not self.cfg.enabled or clip.shape[0] == 0:
            return clip

        gen = rng if rng is not None else np.random.default_rng()
        out = clip.copy()

        if self.cfg.speed_jitter > 0 and gen.random() < self.cfg.speed_prob and out.shape[0] >= 2:
            factor = float(gen.uniform(1.0 - self.cfg.speed_jitter, 1.0 + self.cfg.speed_jitter))
            new_t = max(2, int(round(out.shape[0] * factor)))
            out = resample_clip(out, new_t)

        if self.cfg.frame_drop_prob > 0 and out.shape[0] > self.cfg.min_frames:
            keep = gen.random(out.shape[0]) >= self.cfg.frame_drop_prob
            if int(keep.sum()) >= self.cfg.min_frames:
                out = out[keep]

        if self.cfg.swap_mirror_prob > 0 and gen.random() < self.cfg.swap_mirror_prob:
            out = self._swap_and_mirror_x(out)

        if self.cfg.rot_deg > 0 and gen.random() < self.cfg.rot_prob:
            angle = float(np.deg2rad(gen.uniform(-self.cfg.rot_deg, self.cfg.rot_deg)))
            out = self._rotate_hands_2d(out, angle)

        if self.cfg.scale_jitter > 0 and gen.random() < self.cfg.scale_prob:
            scale = float(gen.uniform(1.0 - self.cfg.scale_jitter, 1.0 + self.cfg.scale_jitter))
            out[:, :COORD_END] *= scale

        if self.cfg.noise_std > 0 and gen.random() < self.cfg.noise_prob:
            out = self._add_masked_noise(out, self.cfg.noise_std, gen)

        if self.cfg.hand_zero_prob > 0 and gen.random() < self.cfg.hand_zero_prob:
            out = self._zero_short_hand_window(out, self.cfg.hand_zero_max_frames, gen)

        return out

    @staticmethod
    def _rotate_hands_2d(clip: np.ndarray, angle_rad: float) -> np.ndarray:
        c, s = np.cos(angle_rad), np.sin(angle_rad)
        for sl in (HAND_A_SLICE, HAND_B_SLICE):
            pts = clip[:, sl].reshape(clip.shape[0], 21, 3)
            x = pts[:, :, 0].copy()
            y = pts[:, :, 1].copy()
            pts[:, :, 0] = c * x - s * y
            pts[:, :, 1] = s * x + c * y
            clip[:, sl] = pts.reshape(clip.shape[0], 63)
        return clip

    @staticmethod
    def _swap_and_mirror_x(clip: np.ndarray) -> np.ndarray:
        # Mirror x across all 3D landmark blocks (step 3: x, y, z)
        clip[:, 0:COORD_END:3] *= -1.0

        # Swap L/R pose pairs: (129:132 <-> 132:135), (135:138 <-> 138:141), (141:144 <-> 144:147)
        pose = clip[:, POSE_SLICE].reshape(clip.shape[0], 7, 3).copy()
        pose[:, [1, 2, 3, 4, 5, 6]] = pose[:, [2, 1, 4, 3, 6, 5]]
        clip[:, POSE_SLICE] = pose.reshape(clip.shape[0], 21)

        # Swap hand A and hand B slots, body-frame wrists, and flags
        ha = clip[:, HAND_A_SLICE].copy()
        clip[:, HAND_A_SLICE] = clip[:, HAND_B_SLICE]
        clip[:, HAND_B_SLICE] = ha

        wa = clip[:, WRIST_A_SLICE].copy()
        clip[:, WRIST_A_SLICE] = clip[:, WRIST_B_SLICE]
        clip[:, WRIST_B_SLICE] = wa

        fa = clip[:, HAND_A_FLAG].copy()
        clip[:, HAND_A_FLAG] = clip[:, HAND_B_FLAG]
        clip[:, HAND_B_FLAG] = fa
        return clip

    @staticmethod
    def _add_masked_noise(
        clip: np.ndarray, std: float, gen: np.random.Generator
    ) -> np.ndarray:
        noise = gen.normal(0.0, std, size=(clip.shape[0], COORD_END)).astype(np.float32)
        mask = np.zeros((clip.shape[0], COORD_END), dtype=np.float32)
        mask[:, HAND_A_SLICE] = clip[:, HAND_A_FLAG : HAND_A_FLAG + 1]
        mask[:, WRIST_A_SLICE] = clip[:, HAND_A_FLAG : HAND_A_FLAG + 1]
        mask[:, HAND_B_SLICE] = clip[:, HAND_B_FLAG : HAND_B_FLAG + 1]
        mask[:, WRIST_B_SLICE] = clip[:, HAND_B_FLAG : HAND_B_FLAG + 1]
        mask[:, POSE_SLICE] = clip[:, POSE_FLAG : POSE_FLAG + 1]
        clip[:, :COORD_END] += noise * mask
        return clip

    @staticmethod
    def _zero_short_hand_window(
        clip: np.ndarray, max_frames: int, gen: np.random.Generator
    ) -> np.ndarray:
        t = clip.shape[0]
        if t < 2 or max_frames < 1:
            return clip
        win = int(gen.integers(1, min(max_frames, t) + 1))
        start = int(gen.integers(0, t - win + 1))
        if gen.random() < 0.7:
            hand_sl, wrist_sl, flag_idx = HAND_A_SLICE, WRIST_A_SLICE, HAND_A_FLAG
        else:
            hand_sl, wrist_sl, flag_idx = HAND_B_SLICE, WRIST_B_SLICE, HAND_B_FLAG
        clip[start : start + win, hand_sl] = 0.0
        clip[start : start + win, wrist_sl] = 0.0
        clip[start : start + win, flag_idx] = 0.0
        return clip
