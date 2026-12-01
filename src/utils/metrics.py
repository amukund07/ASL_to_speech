from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class EvalResult:
    loss: float
    top1: float
    top5: float
    preds: np.ndarray
    targets: np.ndarray
    participants: list[str]


def topk_counts(logits: torch.Tensor, targets: torch.Tensor, ks: tuple[int, ...] = (1, 5)) -> list[int]:
    max_k = min(max(ks), logits.size(1))
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    correct = pred.eq(targets.view(-1, 1).expand_as(pred))
    counts: list[int] = []
    for k in ks:
        k_eff = min(k, logits.size(1))
        counts.append(int(correct[:, :k_eff].any(dim=1).sum().item()))
    return counts


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> EvalResult:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    correct1 = 0
    correct5 = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_participants: list[str] = []

    for x, y, participants in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)

        bs = y.size(0)
        if criterion is not None:
            total_loss += float(criterion(logits, y).item()) * bs

        c1, c5 = topk_counts(logits, y, ks=(1, 5))
        correct1 += c1
        correct5 += c5
        total_samples += bs

        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(y.cpu().numpy())
        all_participants.extend(list(participants))

    if total_samples == 0:
        raise ValueError("Evaluation DataLoader is empty")

    return EvalResult(
        loss=total_loss / total_samples if criterion is not None else 0.0,
        top1=correct1 / total_samples,
        top5=correct5 / total_samples,
        preds=np.concatenate(all_preds),
        targets=np.concatenate(all_targets),
        participants=all_participants,
    )
