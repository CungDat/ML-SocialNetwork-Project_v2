"""Xuất models/phobert_vihos sang ONNX FP32 và lượng tử hóa động INT8, so độ lệch điểm và độ trễ với bản PyTorch.

Chạy (khi đã cài torch, transformers, underthesea, onnx, onnxruntime):
  python scripts/export_onnx.py [--n 200] [--warmup 10]
  python scripts/export_onnx.py --smoke    # dữ liệu mẫu data/sample -> results/smoke/ (synthetic=True)

Ghi kết quả so sánh qua write_report; không đổi scorer.kind mặc định và không tự cài thư viện.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from services.moderation.phobert_scorer import _sha256  # noqa: E402


def export_fp32_onnx(model_dir: Path, onnx_path: Path, max_len: int, opset: int = 14) -> Path:
    """Xuất mô hình phân loại chuỗi sang ONNX FP32 với trục batch và độ dài câu động."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir, onnx_path = Path(model_dir), Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).eval()
    sample = tokenizer(["chào bạn"], truncation=True, max_length=max_len, padding=True, return_tensors="pt")

    class _LogitsOnly(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = _LogitsOnly(model).eval()
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (sample["input_ids"], sample["attention_mask"]),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                          "logits": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
        )
    return onnx_path


def quantize_int8_onnx(fp32_path: Path, int8_path: Path) -> Path:
    """Lượng tử hóa động INT8 (QInt8) cho mô hình ONNX CPU."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32_path, int8_path = Path(fp32_path), Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    return int8_path


def _latency_summary(times_ms: list[float]) -> dict:
    arr = np.asarray(times_ms, dtype=float)
    return {
        "min": float(arr.min()), "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)), "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)), "max": float(arr.max()),
    }


def compare_scorers(ref_scorer, cand_scorer, texts: list[str], warmup: int = 10,
                    clock: Callable[[], float] = time.perf_counter) -> dict:
    """So độ lệch xác suất và độ trễ giữa scorer gốc và scorer ứng viên trên cùng danh sách câu."""
    if not texts or warmup < 0 or warmup >= len(texts):
        raise ValueError("cần len(texts) > warmup >= 0")

    def run_one(scorer) -> tuple[np.ndarray, list[float]]:
        probs, times = [], []
        for i, t in enumerate(texts):
            t0 = clock()
            p = float(scorer.score(t))
            dt_ms = (clock() - t0) * 1000.0
            if i >= warmup:
                probs.append(p)
                times.append(dt_ms)
        return np.asarray(probs, dtype=float), times

    ref_p, ref_t = run_one(ref_scorer)
    cand_p, cand_t = run_one(cand_scorer)
    diff = np.abs(cand_p - ref_p)
    ref_lat, cand_lat = _latency_summary(ref_t), _latency_summary(cand_t)
    return {
        "n": int(len(diff)),
        "warmup": int(warmup),
        "score_diff": {
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "p95_abs_diff": float(np.percentile(diff, 95)),
            "p99_abs_diff": float(np.percentile(diff, 99)),
            "sign_agreement_at_0.5": float(np.mean((ref_p >= 0.5) == (cand_p >= 0.5))),
        },
        "ref_latency_ms": ref_lat,
        "cand_latency_ms": cand_lat,
        "speedup_p50": float(ref_lat["p50"] / cand_lat["p50"]) if cand_lat["p50"] > 0 else None,
        "speedup_mean": float(ref_lat["mean"] / cand_lat["mean"]) if cand_lat["mean"] > 0 else None,
    }


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    svc_cfg = load_config("service")
    phobert_cfg = svc_cfg["scorer"]["phobert"]
    onnx_cfg = svc_cfg["scorer"]["onnx"]
    train_cfg = load_config("phobert")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", default=str(ROOT / phobert_cfg["model_dir"]))
    parser.add_argument("--out-dir", default=str((ROOT / onnx_cfg["model_path"]).parent))
    parser.add_argument("--calibration", default=str(ROOT / phobert_cfg["calibration"]))
    parser.add_argument("--n", type=int, default=200, help="số câu đo (0 = toàn bộ tập test)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--report-name", default="onnx_phobert_compare")
    parser.add_argument("--smoke", action="store_true", help="chạy trên data/sample (ghi results/smoke/)")
    args = parser.parse_args(argv)

    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as e:
        print(f"Thiếu thư viện xuất/chạy ONNX ({e.name}); không tự cài đặt.", file=sys.stderr)
        return 2

    import pandas as pd
    from src.data.load_vihos import build_vihos_splits
    from services.moderation.onnx_scorer import OnnxPhoBertScorer
    from services.moderation.phobert_scorer import PhoBertScorer

    model_dir, out_dir, cal_path = Path(args.model_dir), Path(args.out_dir), Path(args.calibration)
    max_len, segmenter = int(train_cfg["train"]["max_len"]), train_cfg["segmenter"]
    pre = load_config("data")["preprocess"]
    bounds = tuple(load_config("calibration")["temperature"]["bounds"])

    fp32_path = export_fp32_onnx(model_dir, out_dir / "model_fp32.onnx", max_len=max_len)
    int8_path = quantize_int8_onnx(fp32_path, out_dir / "model_int8.onnx")

    ref = PhoBertScorer.load(model_dir, cal_path, phobert_cfg["model_version"], pre, bounds, segmenter, max_len, None)
    onnx_fp32 = OnnxPhoBertScorer.load(fp32_path, model_dir, cal_path, f"{phobert_cfg['model_version']}_onnx_fp32",
                                       pre, bounds, segmenter, max_len, None)
    onnx_int8 = OnnxPhoBertScorer.load(int8_path, model_dir, cal_path, onnx_cfg["model_version"],
                                       pre, bounds, segmenter, max_len, None)

    if args.smoke:
        texts = pd.read_csv(ROOT / train_cfg["smoke"]["dataset_path"], encoding="utf-8")["text"].astype(str).tolist()
        dataset, split, synthetic = "sample", "smoke_sample", True
    else:
        texts = build_vihos_splits()[0]["test"]["text"].astype(str).tolist()
        dataset, split, synthetic = "vihos", "test", False

    if args.n > 0:
        texts = texts[:args.n + args.warmup]
    warmup = min(args.warmup, max(0, len(texts) - 1))

    metrics = {
        "artifacts": {
            "fp32_bytes": int(fp32_path.stat().st_size),
            "fp32_sha256": _sha256(fp32_path),
            "int8_bytes": int(int8_path.stat().st_size),
            "int8_sha256": _sha256(int8_path),
        },
        "fp32_vs_pytorch": compare_scorers(ref, onnx_fp32, texts, warmup=warmup),
        "int8_vs_pytorch": compare_scorers(ref, onnx_int8, texts, warmup=warmup),
    }
    out = write_report(
        args.report_name,
        metrics,
        meta={"dataset": dataset, "split": split, "synthetic": synthetic,
              "ref_model": phobert_cfg["model_version"], "cand_model": onnx_cfg["model_version"]},
    )
    print(f"Written: {out}")
    print(f"INT8 sha256: {metrics['artifacts']['int8_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
