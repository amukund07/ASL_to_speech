from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.augment import AugmentConfig, LandmarkAugmenter
from src.data.dataset import SignLandmarkDataset
from src.data.preprocess import PreprocessConfig
from src.data.vocab import Vocab


@dataclass
class LoaderConfig:
    batch_size: int = 64
    num_workers: int = 0
    weighted_sampling: bool = True
    cache_eval: bool = True


def _build_weighted_sampler(labels: list[int]) -> WeightedRandomSampler:
    counts = Counter(labels)
    weights = [1.0 / counts[lbl] for lbl in labels]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )


def build_dataloader(
    manifest_path: str | Path,
    vocab: Vocab,
    preprocess_cfg: PreprocessConfig,
    loader_cfg: LoaderConfig,
    data_root: str | Path = ".",
    is_train: bool = False,
    augment_cfg: AugmentConfig | None = None,
) -> tuple[SignLandmarkDataset, DataLoader]:
    """Create a split-isolated Dataset and DataLoader."""
    augment_fn = LandmarkAugmenter(augment_cfg) if (is_train and augment_cfg and augment_cfg.enabled) else None
    dataset = SignLandmarkDataset(
        manifest_path=manifest_path,
        vocab=vocab,
        preprocess_cfg=preprocess_cfg,
        data_root=data_root,
        augment_fn=augment_fn,
        cache=(not is_train and loader_cfg.cache_eval),
    )

    sampler = None
    shuffle = is_train
    if is_train and loader_cfg.weighted_sampling and len(dataset) > 0:
        sampler = _build_weighted_sampler(dataset.labels)
        shuffle = False

    pin_memory = torch.cuda.is_available()
    persistent = loader_cfg.num_workers > 0

    loader = DataLoader(
        dataset,
        batch_size=loader_cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=loader_cfg.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        drop_last=False,
    )
    return dataset, loader
