"""Đo ảnh hưởng của gần-trùng giữa train và test ViHOS lên số đo TF-IDF (REVIEW F-25).

Chạy: python scripts/near_duplicates.py  -> results/near_duplicates_vihos.json
Một câu test là gần-trùng nếu trùng khóa rộng (bỏ dấu) với train, hoặc cosine TF-IDF ký tự với câu train gần nhất
đạt ngưỡng trong configs/quality.yaml. Chỉ đo; không đổi split.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.evaluate import classification_metrics, write_report  # noqa: E402
from src.moderation.train_tfidf import LABELS, NAMES  # noqa: E402
from services.moderation.factory import load_scorer  # noqa: E402


def near_duplicate_mask(train: pd.DataFrame, test: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    vec = TfidfVectorizer(analyzer=cfg["analyzer"], ngram_range=tuple(cfg["ngram_range"]), lowercase=True)
    a = vec.fit_transform(train["text"])
    b = vec.transform(test["text"])  # vector đã chuẩn hóa L2 nên tích vô hướng là cosine
    best = np.concatenate([np.asarray((b[i:i + 500] @ a.T).max(axis=1).todense()).ravel()
                           for i in range(0, b.shape[0], 500)])
    keys = set(train["_loose_key"])
    return (test["_loose_key"].isin(keys).to_numpy() | (best >= cfg["cosine"])), best


def compare(y: np.ndarray, p: np.ndarray, flags: np.ndarray) -> dict:
    y, p, flags = np.asarray(y).astype(int), np.asarray(p, dtype=float), np.asarray(flags, dtype=bool)
    out = {"n_near_duplicates": int(flags.sum())}
    for name, mask in (("all", np.ones(len(y), bool)), ("without_near_duplicates", ~flags),
                       ("only_near_duplicates", flags)):
        out[name] = classification_metrics(y[mask], (p[mask] >= 0.5).astype(int), LABELS, NAMES, probs=p[mask]) \
            if mask.any() else None
    return out


def main() -> int:
    setup_utf8()
    cfg = load_config("quality")["near_duplicate"]
    scorer = load_scorer(load_config("service"), model_path=ROOT / load_config("tfidf")["output"]["model_path"])
    if scorer is None:
        print("LỖI: chưa có mô hình TF-IDF", file=sys.stderr)
        return 1
    splits, _ = build_vihos_splits()
    flags, _ = near_duplicate_mask(splits["train"], splits["test"], cfg)
    probs = scorer.score_many(splits["test"]["text"])
    out = write_report("near_duplicates_vihos", {"criteria": cfg, **compare(splits["test"]["label"], probs, flags)},
                       meta={"dataset": "vihos", "split": "test", "synthetic": False, "model": "tfidf+calibration",
                             "purpose": "near_duplicate_sensitivity"})
    print(f"Written: {out} (gần-trùng: {int(flags.sum())}/{len(flags)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
