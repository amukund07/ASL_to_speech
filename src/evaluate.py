from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from src.data.loaders import build_dataloader
from src.data.vocab import Vocab
from src.models.registry import build_model
from src.utils import (
    evaluate_classifier,
    load_config,
    make_loader_config,
    make_preprocess_config,
)


def _save_confusion_matrix(
    cm: np.ndarray, out_path: Path, labels: list[str]
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping confusion matrix plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_title("Test Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    if len(labels) <= 40:
        ticks = np.arange(len(labels))
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticklabels(labels, fontsize=6)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained sign classifier on test split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    run_dir = args.checkpoint.parent
    out_dir = args.out_dir or run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or load_config(run_dir / "config.yaml")
    vocab = Vocab.load(run_dir / "vocab.json")

    prep_cfg = make_preprocess_config(cfg)
    loader_cfg = make_loader_config(cfg)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]

    manifest_key = "test_manifest" if args.split == "test" else "val_manifest"
    _, loader = build_dataloader(
        manifest_path=data_cfg[manifest_key],
        vocab=vocab,
        preprocess_cfg=prep_cfg,
        loader_cfg=loader_cfg,
        data_root=data_cfg.get("data_root", "."),
        is_train=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        name=model_cfg["name"],
        input_dim=prep_cfg.feature_dim,
        num_classes=vocab.num_classes,
        dropout=float(model_cfg.get("dropout", 0.3)),
        pooling=str(model_cfg.get("pooling", "avg")),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])

    res = evaluate_classifier(model, loader, device)
    print(f"Split: {args.split} | Samples: {len(res.targets)} | Top-1: {res.top1:.4f} | Top-5: {res.top5:.4f}")

    # Per-signer accuracy
    signer_correct: Counter[str] = Counter()
    signer_total: Counter[str] = Counter()
    for pred, tgt, signer in zip(res.preds, res.targets, res.participants):
        signer_total[signer] += 1
        if pred == tgt:
            signer_correct[signer] += 1

    print("\nPer-signer accuracy:")
    for signer in sorted(signer_total):
        acc = signer_correct[signer] / signer_total[signer]
        print(f"  {signer}: {acc:.4f} ({signer_correct[signer]}/{signer_total[signer]})")

    # Per-class accuracy
    class_correct: Counter[int] = Counter()
    class_total: Counter[int] = Counter()
    for pred, tgt in zip(res.preds, res.targets):
        class_total[int(tgt)] += 1
        if pred == tgt:
            class_correct[int(tgt)] += 1

    per_class_path = out_dir / f"per_class_{args.split}.csv"
    with per_class_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "gloss", "spoken_word", "correct", "total", "accuracy"])
        for cid in range(vocab.num_classes):
            tot = class_total[cid]
            cor = class_correct[cid]
            acc = cor / tot if tot > 0 else 0.0
            writer.writerow([cid, vocab.decode(cid), vocab.spoken(cid), cor, tot, f"{acc:.4f}"])

    # Confusion matrix & most confused pairs
    n = vocab.num_classes
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (res.targets, res.preds), 1)
    _save_confusion_matrix(cm, out_dir / f"confusion_matrix_{args.split}.png", vocab.id_to_gloss)

    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    for tgt, pred in zip(res.targets, res.preds):
        if tgt != pred:
            pair_counts[(vocab.spoken(int(tgt)), vocab.spoken(int(pred)))] += 1

    print("\nMost confused pairs (true -> predicted):")
    for (t_word, p_word), count in sorted(pair_counts.items(), key=lambda x: -x[1])[:20]:
        print(f"  {t_word} -> {p_word}: {count}")


if __name__ == "__main__":
    main()
