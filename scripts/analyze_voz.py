"""Phân tích VOZ-HSD theo chunk: phân bố nhãn, độ dài, phân bố probs theo nhãn.

CHỈ PHÂN TÍCH. Không tạo tập train/val/test từ VOZ (dataset card: nhãn AI chỉ dùng để phân tích).
Số liệu ghi qua write_report -> results/voz_analysis.json (synthetic=False, chỉ dùng cho data card).

Chạy: python scripts/analyze_voz.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402

PROB_BINS = np.linspace(0.0, 1.0, 11)


def main() -> None:
    setup_utf8()
    cfg = load_config("data")["voz"]
    path = ROOT / cfg["path"]
    cols = cfg["columns"]
    if not path.exists():
        raise FileNotFoundError(f"Không thấy file VOZ: {path}")

    n_rows = 0
    n_missing_text = 0
    label_counts: dict[int, int] = {}
    len_sum = 0.0
    len_max = 0
    prob_hist = {0: np.zeros(10, dtype=np.int64), 1: np.zeros(10, dtype=np.int64)}
    n_probs_missing = 0

    reader = pd.read_csv(
        path, usecols=[cols["text"], cols["label"], cols["prob"]],
        chunksize=cfg["chunksize"], encoding="utf-8",
    )
    for chunk in reader:
        n_rows += len(chunk)
        text = chunk[cols["text"]]
        n_missing_text += int(text.isna().sum())
        text = text.fillna("").astype(str)
        lengths = text.str.len().to_numpy()
        len_sum += float(lengths.sum())
        len_max = max(len_max, int(lengths.max()) if len(lengths) else 0)

        labels = pd.to_numeric(chunk[cols["label"]], errors="coerce")
        for lab, cnt in labels.value_counts(dropna=False).items():
            key = int(lab) if pd.notna(lab) else -1
            label_counts[key] = label_counts.get(key, 0) + int(cnt)

        probs = pd.to_numeric(chunk[cols["prob"]], errors="coerce")
        n_probs_missing += int(probs.isna().sum())
        for lab in (0, 1):
            m = (labels == lab) & probs.notna()
            if m.any():
                h, _ = np.histogram(probs[m].to_numpy(), bins=PROB_BINS)
                prob_hist[lab] += h

    ncls = sum(label_counts.get(k, 0) for k in (0, 1))
    metrics = {
        "n_rows": n_rows,
        "n_missing_text": n_missing_text,
        "label_counts": {str(k): v for k, v in sorted(label_counts.items())},
        "positive_rate": (label_counts.get(1, 0) / ncls) if ncls else None,
        "text_length_chars": {
            "mean": (len_sum / n_rows) if n_rows else None,
            "max": len_max,
        },
        "probs_missing": n_probs_missing,
        "probs_hist_by_label": {
            str(lab): prob_hist[lab].tolist() for lab in (0, 1)
        },
        "probs_bin_edges": PROB_BINS.tolist(),
    }
    out = write_report(
        "voz_analysis",
        metrics,
        meta={
            "dataset": "voz_hsd",
            "split": "all_rows_analysis_only",
            "synthetic": False,
            "purpose": "analysis_only_no_training",
            "source_file": str(cfg["path"]),
        },
    )
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
