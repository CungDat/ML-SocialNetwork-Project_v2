"""Phép tính vận hành: đường precision/recall theo ngưỡng, prevalence từ mẫu người gán, proactive rate.

Không hàm nào ở đây chọn ngưỡng: chọn ngưỡng là việc của người.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def threshold_curve(y: np.ndarray, p: np.ndarray, thresholds: list[float], prevalences: list[float]) -> list[dict]:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    out = []
    for t in thresholds:
        flag = p >= t
        tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
        fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
        recall, fpr = _ratio(tp, tp + fn), _ratio(fp, fp + tn)
        at = {}
        for prev in prevalences:
            ok = recall is not None and fpr is not None and recall * prev + fpr * (1 - prev) > 0
            at[str(prev)] = recall * prev / (recall * prev + fpr * (1 - prev)) if ok else None
        out.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": _ratio(tp, tp + fp),
                    "recall": recall, "fpr": fpr, "precision_at_prevalence": at})
    return out


def wilson_interval(k: int, n: int, confidence: float) -> tuple[float, float]:
    if n <= 0 or not 0 <= k <= n or not 0 < confidence < 1:
        raise ValueError("cần n > 0, 0 <= k <= n, 0 < confidence < 1")
    z = float(norm.ppf(1 - (1 - confidence) / 2))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (0.0 if k == 0 else float(centre - half)), (1.0 if k == n else float(centre + half))


def prevalence_estimate(df: pd.DataFrame, gold_cfg: dict, confidence: float) -> dict:
    """Tỉ lệ nội dung vi phạm trên mẫu ngẫu nhiên đều do NGƯỜI gán nhãn (theo nội dung, không theo lượt xem)."""
    labels = df["label"].astype(str).str.strip().str.upper()
    unknown = sorted(set(labels) - set(gold_cfg["labels"]))
    if not len(df) or unknown:
        raise ValueError(f"mọi dòng mẫu phải có nhãn thuộc {gold_cfg['labels']}; nhãn lạ/trống: {unknown[:5]}")
    k, n = int(labels.isin(gold_cfg["toxic_labels"]).sum()), len(df)
    low, high = wilson_interval(k, n, confidence)
    return {"n": n, "n_violating": k, "prevalence": k / n, "low": low, "high": high, "confidence": confidence}


def proactive_summary(restricted: int, found_by_machine: int, reports: int) -> dict:
    """Proactive rate: trong các nội dung moderator đã hạn chế, phần máy tự hạn chế/đưa vào hàng đợi ngay
    từ đầu (trước mọi báo cáo của người dùng)."""
    return {"restricted_by_moderator": restricted, "restricted_found_by_machine": found_by_machine,
            "user_reports": reports, "proactive_rate": _ratio(found_by_machine, restricted)}
