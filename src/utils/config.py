from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.data.augment import AugmentConfig
from src.data.loaders import LoaderConfig
from src.data.preprocess import PreprocessConfig


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {path}")
    return data


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def make_preprocess_config(cfg: dict[str, Any]) -> PreprocessConfig:
    p = cfg.get("preprocess", {})
    return PreprocessConfig(
        target_frames=int(p.get("target_frames", 32)),
        pad_frames=int(p.get("pad_frames", 2)),
        max_gap=int(p.get("max_gap", 3)),
        include_velocity=bool(p.get("include_velocity", True)),
        feature_dim=int(p.get("feature_dim", 309)),
    )


def make_augment_config(cfg: dict[str, Any]) -> AugmentConfig:
    a = cfg.get("augment", {})
    return AugmentConfig(
        enabled=bool(a.get("enabled", True)),
        rot_deg=float(a.get("rot_deg", 15.0)),
        rot_prob=float(a.get("rot_prob", 0.5)),
        scale_jitter=float(a.get("scale_jitter", 0.1)),
        scale_prob=float(a.get("scale_prob", 0.5)),
        noise_std=float(a.get("noise_std", 0.01)),
        noise_prob=float(a.get("noise_prob", 0.5)),
        speed_jitter=float(a.get("speed_jitter", 0.15)),
        speed_prob=float(a.get("speed_prob", 0.5)),
        frame_drop_prob=float(a.get("frame_drop_prob", 0.08)),
        min_frames=int(a.get("min_frames", 4)),
        swap_mirror_prob=float(a.get("swap_mirror_prob", 0.25)),
        hand_zero_prob=float(a.get("hand_zero_prob", 0.15)),
        hand_zero_max_frames=int(a.get("hand_zero_max_frames", 3)),
    )


def make_loader_config(cfg: dict[str, Any]) -> LoaderConfig:
    d = cfg.get("data", {})
    return LoaderConfig(
        batch_size=int(d.get("batch_size", 64)),
        num_workers=int(d.get("num_workers", 0)),
        weighted_sampling=bool(d.get("weighted_sampling", True)),
        cache_eval=bool(d.get("cache_eval", True)),
    )
