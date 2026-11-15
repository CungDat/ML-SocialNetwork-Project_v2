"""Đánh giá + ghi báo cáo. Nguồn duy nhất của số liệu trong báo cáo.

write_report ghi results/<name>.json; nếu synthetic=True thì ép vào results/smoke/
để không bao giờ lẫn vào số liệu báo cáo.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
)

from src.common.config import ROOT, load_config


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """ECE theo độ tin cậy của lớp dự đoán. probs: (n, k) hoặc (n,) cho nhị phân (P(lớp 1))."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 1:
        probs = np.stack([1 - probs, probs], axis=1)
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y_true, y_pred, labels: list[int], names: list[str], probs=None) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    out = {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "macro_f1": float(np.mean(f1)),
        "per_class": {
            names[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i in range(len(labels))
        },
    }
    if probs is not None:
        probs = np.asarray(probs, dtype=float)
        out["ece"] = expected_calibration_error(probs, y_true)
        if len(labels) == 2:
            pos = probs if probs.ndim == 1 else probs[:, 1]
            out["pr_auc"] = float(average_precision_score(y_true, pos))
    return out


def write_report(name: str, metrics: dict, meta: dict) -> Path:
    """meta bắt buộc: dataset (str), split (str), synthetic (bool). Ghi kèm seed + thời gian."""
    for k in ("dataset", "split", "synthetic"):
        if k not in meta:
            raise ValueError(f"meta thiếu khóa bắt buộc: {k}")
    paths = load_config("base")["paths"]
    folder = paths["smoke_results"] if meta["synthetic"] else paths["results"]
    out_dir = ROOT / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            **meta,
            "seed": load_config("base")["seed"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reportable": not meta["synthetic"],
        },
        "metrics": metrics,
    }
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
