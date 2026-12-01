from __future__ import annotations

from typing import Callable

import torch.nn as nn

from src.models.tcn import SignTCN

MODEL_REGISTRY: dict[str, Callable[..., nn.Module]] = {
    "tcn": SignTCN,
}


def build_model(
    name: str,
    input_dim: int,
    num_classes: int,
    **kwargs: object,
) -> nn.Module:
    key = name.lower()
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{name}'. Available: {available}")
    return MODEL_REGISTRY[key](input_dim=input_dim, num_classes=num_classes, **kwargs)


def model_summary(model: nn.Module) -> tuple[int, float]:
    """Return (trainable_param_count, float32_size_kb)."""
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_kb = (n_params * 4) / 1024.0
    return n_params, size_kb
