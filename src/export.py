from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src.data.loaders import build_dataloader
from src.data.vocab import Vocab
from src.models.registry import build_model
from src.utils import load_config, make_loader_config, make_preprocess_config, topk_counts


def _benchmark_onnx(onnx_path: Path, samples: np.ndarray, targets: np.ndarray, warmup: int = 10) -> tuple[float, float, float]:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    for i in range(min(warmup, len(samples))):
        sess.run(None, {input_name: samples[i : i + 1]})

    t0 = time.perf_counter()
    logits_list = []
    for i in range(len(samples)):
        out = sess.run(None, {input_name: samples[i : i + 1]})[0]
        logits_list.append(out)
    elapsed = time.perf_counter() - t0
    latency_ms = (elapsed / max(1, len(samples))) * 1000.0

    logits = torch.from_numpy(np.concatenate(logits_list, axis=0))
    y = torch.from_numpy(targets)
    c1, c5 = topk_counts(logits, y, ks=(1, 5))
    return latency_ms, c1 / len(samples), c5 / len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export checkpoint to ONNX / int8 and benchmark on CPU.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--eval-split", type=str, default="val", choices=["val", "test"])
    args = parser.parse_args()

    run_dir = args.checkpoint.parent
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or load_config(run_dir / "config.yaml")
    vocab = Vocab.load(run_dir / "vocab.json")

    prep_cfg = make_preprocess_config(cfg)
    loader_cfg = make_loader_config(cfg)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]

    model = build_model(
        name=model_cfg["name"],
        input_dim=prep_cfg.feature_dim,
        num_classes=vocab.num_classes,
        dropout=float(model_cfg.get("dropout", 0.3)),
        pooling=str(model_cfg.get("pooling", "avg")),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    onnx_fp32 = run_dir / "model_fp32.onnx"
    dummy = torch.randn(1, prep_cfg.target_frames, prep_cfg.feature_dim, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_fp32),
        input_names=["landmarks"],
        output_names=["logits"],
        dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    fp32_kb = onnx_fp32.stat().st_size / 1024.0
    print(f"Exported FP32 ONNX: {onnx_fp32} ({fp32_kb:.1f} KB)")

    manifest_key = "test_manifest" if args.eval_split == "test" else "val_manifest"
    _, loader = build_dataloader(
        manifest_path=data_cfg[manifest_key],
        vocab=vocab,
        preprocess_cfg=prep_cfg,
        loader_cfg=loader_cfg,
        data_root=data_cfg.get("data_root", "."),
        is_train=False,
    )
    xs, ys = [], []
    for x, y, _ in loader:
        xs.append(x.numpy())
        ys.append(y.numpy())
    samples = np.concatenate(xs, axis=0)
    targets = np.concatenate(ys, axis=0)

    try:
        fp32_ms, fp32_top1, fp32_top5 = _benchmark_onnx(onnx_fp32, samples, targets)
        print(f"FP32 ONNX ({args.eval_split}): latency={fp32_ms:.3f} ms/sample | top1={fp32_top1:.4f} | top5={fp32_top5:.4f}")
    except ImportError:
        print("onnxruntime not installed; skipping ONNX CPU benchmark and int8 quantization.")
        return

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        onnx_int8 = run_dir / "model_int8.onnx"
        quantize_dynamic(str(onnx_fp32), str(onnx_int8), weight_type=QuantType.QInt8)
        int8_kb = onnx_int8.stat().st_size / 1024.0
        int8_ms, int8_top1, int8_top5 = _benchmark_onnx(onnx_int8, samples, targets)
        print(
            f"INT8 ONNX ({args.eval_split}): {int8_kb:.1f} KB | "
            f"latency={int8_ms:.3f} ms/sample | top1={int8_top1:.4f} (drop={fp32_top1 - int8_top1:+.4f}) | "
            f"top5={int8_top5:.4f}"
        )
    except Exception as exc:
        print(f"INT8 quantization skipped: {exc}")


if __name__ == "__main__":
    main()
