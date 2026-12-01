from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from src.data.loaders import build_dataloader
from src.data.vocab import Vocab
from src.models.registry import build_model, model_summary
from src.utils import (
    evaluate_classifier,
    load_config,
    make_augment_config,
    make_loader_config,
    make_preprocess_config,
    save_config,
    set_seed,
    topk_counts,
)


def _make_run_dir(runs_dir: str | Path, model_name: str, run_name: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = run_name if run_name else f"{stamp}_{model_name}"
    run_dir = Path(runs_dir) / folder
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train isolated-sign TCN classifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    prep_cfg = make_preprocess_config(cfg)
    aug_cfg = make_augment_config(cfg)
    loader_cfg = make_loader_config(cfg)
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]

    vocab = Vocab.from_words_file(data_cfg["words_file"])
    run_dir = _make_run_dir(cfg.get("runs_dir", "runs"), model_cfg["name"], args.run_name)
    save_config(cfg, run_dir / "config.yaml")
    vocab.save(run_dir / "vocab.json")

    train_ds, train_loader = build_dataloader(
        manifest_path=data_cfg["train_manifest"],
        vocab=vocab,
        preprocess_cfg=prep_cfg,
        loader_cfg=loader_cfg,
        data_root=data_cfg.get("data_root", "."),
        is_train=True,
        augment_cfg=aug_cfg,
    )
    val_ds, val_loader = build_dataloader(
        manifest_path=data_cfg["val_manifest"],
        vocab=vocab,
        preprocess_cfg=prep_cfg,
        loader_cfg=loader_cfg,
        data_root=data_cfg.get("data_root", "."),
        is_train=False,
    )

    model = build_model(
        name=model_cfg["name"],
        input_dim=prep_cfg.feature_dim,
        num_classes=vocab.num_classes,
        dropout=float(model_cfg.get("dropout", 0.3)),
        pooling=str(model_cfg.get("pooling", "avg")),
    ).to(device)

    n_params, size_kb = model_summary(model)
    print(f"Run dir: {run_dir}")
    print(f"Device: {device} | Classes: {vocab.num_classes} | Train: {len(train_ds)} | Val: {len(val_ds)}")
    print(f"Model: {model_cfg['name']} | Params: {n_params:,} | Float32 size: {size_kb:.1f} KB")

    epochs = int(train_cfg["epochs"])
    lr = float(train_cfg["lr"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    sched_name = str(train_cfg.get("scheduler", "cosine")).lower()
    if sched_name == "onecycle":
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=epochs,
            steps_per_epoch=max(1, len(train_loader)),
        )
        step_per_batch = True
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=float(train_cfg.get("min_lr", 1e-5)),
        )
        step_per_batch = False

    criterion = nn.CrossEntropyLoss(label_smoothing=float(train_cfg.get("label_smoothing", 0.1)))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 12))

    best_val_top1 = -1.0
    epochs_without_improve = 0
    log_path = run_dir / "metrics.jsonl"

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_c1 = 0
        tr_c5 = 0
        tr_n = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{epochs:03d}", leave=False)
        for x, y, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if step_per_batch:
                scheduler.step()

            bs = y.size(0)
            tr_loss += float(loss.item()) * bs
            c1, c5 = topk_counts(logits.detach(), y, ks=(1, 5))
            tr_c1 += c1
            tr_c5 += c5
            tr_n += bs
            pbar.set_postfix(loss=f"{tr_loss / tr_n:.3f}", top1=f"{tr_c1 / tr_n:.3f}")

        if not step_per_batch:
            scheduler.step()

        val_res = evaluate_classifier(model, val_loader, device, criterion=criterion)
        tr_loss /= max(1, tr_n)
        tr_top1 = tr_c1 / max(1, tr_n)
        tr_top5 = tr_c5 / max(1, tr_n)
        cur_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": tr_loss,
            "train_top1": tr_top1,
            "train_top5": tr_top5,
            "val_loss": val_res.loss,
            "val_top1": val_res.top1,
            "val_top5": val_res.top5,
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        tqdm.write(
            f"Epoch {epoch:03d}/{epochs:03d} | lr={cur_lr:.2e} | "
            f"train loss={tr_loss:.4f} top1={tr_top1:.3f} top5={tr_top5:.3f} | "
            f"val loss={val_res.loss:.4f} top1={val_res.top1:.3f} top5={val_res.top5:.3f}"
        )

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_top1": val_res.top1,
            "val_top5": val_res.top5,
            "config": cfg,
        }
        torch.save(ckpt, run_dir / "last.pt")

        if val_res.top1 > best_val_top1:
            best_val_top1 = val_res.top1
            epochs_without_improve = 0
            torch.save(ckpt, run_dir / "best.pt")
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best val top1={best_val_top1:.3f})")
                break

    print(f"Training complete. Best val top1={best_val_top1:.3f}. Saved to {run_dir}")


if __name__ == "__main__":
    main()
