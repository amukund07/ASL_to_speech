from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPool1d(nn.Module):
    """Lightweight additive attention pooling over time."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        xt = x.transpose(1, 2)  # (B, T, C)
        weights = torch.softmax(self.score(xt), dim=1)  # (B, T, 1)
        return torch.sum(xt * weights, dim=1)


class SignTCN(nn.Module):
    """Compact 1D dilated TCN for isolated-sign landmark classification."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        dropout: float = 0.3,
        pooling: str = "avg",
    ) -> None:
        super().__init__()
        if pooling not in {"avg", "attn"}:
            raise ValueError(f"Unsupported pooling '{pooling}', expected 'avg' or 'attn'")

        self.features = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, kernel_size=5, dilation=2, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(128, 128, kernel_size=3, dilation=4, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )

        self.pool = AttentionPool1d(128) if pooling == "attn" else None
        self.head = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        h = self.features(x.transpose(1, 2))
        pooled = self.pool(h) if self.pool is not None else h.mean(dim=-1)
        return self.head(pooled)
