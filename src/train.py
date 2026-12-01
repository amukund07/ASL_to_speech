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


def _resolve_resume_ckpt(
    resume_arg: Path | None,
    runs_dir: str | Path,
    run_name: str | None,
    fresh: bool,
) -> Path | None:
    if fresh:
        return None
    if resume_arg is not None:
        return resume_arg / "last.pt" if resume_arg.is_dir() else resume_arg
    if run_name:
        candidate = Path(runs_dir) / run_name / "last.pt"
        if candidate.exists():
            return candidate
    runs_path = Path(runs_dir)
    if runs_path.exists():
        unfinished = [
            p / "last.pt"
            for p in runs_path.iterdir()
            if p.is_dir() and (p / "last.pt").exists() and not (p / "final.pt").exists()
        ]
        if unfinished:
            return max(unfinished, key=lambda p: p.stat().st_mtime)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Train isolated-sign TCN classifier.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .pt or run folder to resume from.")
    parser.add_argument("--fresh", action="store_true", help="Start a new run even if an unfinished checkpoint exists.")
    args = parser.parse_args()

    cfg_preview = load_config(args.config)
    runs_dir = cfg_preview.get("runs_dir", "runs")
    resume_ckpt_path = _resolve_resume_ckpt(args.resume, runs_dir, args.run_name, args.fresh)
    if resume_ckpt_path is not None and not resume_ckpt_path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt_path}")

    if resume_ckpt_path is not None:
        ckpt_data = torch.load(resume_ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt_data.get("config") or cfg_preview
    else:
        ckpt_data = None
        cfg = cfg_preview

    set_seed(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    prep_cfg = make_preprocess_config(cfg)
    aug_cfg = make_augment_config(cfg)
    loader_cfg = make_loader_config(cfg)
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]

    if resume_ckpt_path is not None:
        run_dir = resume_ckpt_path.parent
        vocab = Vocab.load(run_dir / "vocab.json")
    else:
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
    start_epoch = 1
    log_path = run_dir / "metrics.jsonl"

    if ckpt_data is not None:
        model.load_state_dict(ckpt_data["model_state"])
        optimizer.load_state_dict(ckpt_data["optimizer_state"])
        if "scheduler_state" in ckpt_data:
            scheduler.load_state_dict(ckpt_data["scheduler_state"])
        best_val_top1 = float(ckpt_data.get("best_val_top1", ckpt_data.get("val_top1", -1.0)))
        epochs_without_improve = int(ckpt_data.get("epochs_without_improve", 0))
        start_epoch = int(ckpt_data["epoch"]) + 1
        print(f"Resumed from {resume_ckpt_path} at epoch {start_epoch} (best val top1={best_val_top1:.3f})")

    last_completed_epoch = start_epoch - 1
    pending_best_ckpt: dict | None = None
    try:
        for epoch in range(start_epoch, epochs + 1):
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

            if val_res.top1 > best_val_top1:
                best_val_top1 = val_res.top1
                epochs_without_improve = 0
                is_best = True
            else:
                epochs_without_improve += 1
                is_best = False

            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_top1": best_val_top1,
                "epochs_without_improve": epochs_without_improve,
                "val_top1": val_res.top1,
                "val_top5": val_res.top5,
                "config": cfg,
            }
            if is_best:
                pending_best_ckpt = {
                    **ckpt,
                    "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                }

            if epoch % 10 == 0:
                torch.save(ckpt, run_dir / "last.pt")
                saved_msg = f"Saved last.pt (epoch {epoch})"
                if pending_best_ckpt is not None:
                    torch.save(pending_best_ckpt, run_dir / "best.pt")
                    saved_msg += f" & best.pt (val_top1={best_val_top1:.3f})"
                    pending_best_ckpt = None
                tqdm.write(f"  -> {saved_msg}")

            last_completed_epoch = epoch
            if epochs_without_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best val top1={best_val_top1:.3f})")
                break
    except KeyboardInterrupt:
        if pending_best_ckpt is not None:
            torch.save(pending_best_ckpt, run_dir / "best.pt")
            print(f"\nInterrupted! Saved pending best.pt (val_top1={best_val_top1:.3f}).")
        last_pt = run_dir / "last.pt"
        if last_pt.exists():
            print(f"Resume available from {last_pt}.")
        else:
            print("Interrupted before first 10-epoch checkpoint; no last.pt saved yet.")
        return

    if pending_best_ckpt is not None:
        torch.save(pending_best_ckpt, run_dir / "best.pt")

    final_ckpt = {
        "epoch": last_completed_epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_val_top1": best_val_top1,
        "epochs_without_improve": epochs_without_improve,
        "config": cfg,
    }
    torch.save(final_ckpt, run_dir / "final.pt")
    print(f"Training complete. Best val top1={best_val_top1:.3f}. Saved final.pt and best.pt to {run_dir}")


if __name__ == "__main__":
    main()
