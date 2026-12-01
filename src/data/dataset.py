from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.preprocess import PreprocessConfig, preprocess
from src.data.vocab import Vocab


class SignLandmarkDataset(Dataset):
    """Isolated-sign landmark dataset backed by a split manifest CSV."""

    def __init__(
        self,
        manifest_path: str | Path,
        vocab: Vocab,
        preprocess_cfg: PreprocessConfig,
        data_root: str | Path = ".",
        augment_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        cache: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.vocab = vocab
        self.preprocess_cfg = preprocess_cfg
        self.data_root = Path(data_root)
        self.augment_fn = augment_fn
        self.cache = cache

        self.samples: list[tuple[Path, int, str, str]] = []
        with self.manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                gloss = row["gloss"].strip()
                if gloss not in self.vocab:
                    continue
                npy_rel = Path(row["npy_path"].strip())
                npy_path = npy_rel if npy_rel.is_absolute() or npy_rel.exists() else self.data_root / npy_rel
                label = self.vocab.encode(gloss)
                participant = row["participant"].strip()
                self.samples.append((npy_path, label, participant, gloss))

        self._cache_data: dict[int, tuple[torch.Tensor, int, str]] = {}

    def __len__(self) -> int:
        return len(self.samples)

    @property
    def labels(self) -> list[int]:
        return [s[1] for s in self.samples]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        if self.cache and idx in self._cache_data:
            return self._cache_data[idx]

        npy_path, label, participant, _ = self.samples[idx]
        clip = np.load(npy_path)
        tensor = preprocess(clip, cfg=self.preprocess_cfg, augment_fn=self.augment_fn)
        item = (tensor, label, participant)

        if self.cache:
            self._cache_data[idx] = item
        return item
