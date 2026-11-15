"""Smoke test toàn pipeline: sample -> clean -> split -> TF-IDF+LR -> evaluate -> write_report.

Chạy: make smoke. Kết quả luôn nằm ở results/smoke/ (synthetic=True), KHÔNG dùng cho báo cáo.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.common.config import ROOT, load_config
from src.common.console import setup_utf8
from src.data.preprocess import clean_dataframe
from src.data.split import make_splits
from src.moderation.evaluate import classification_metrics, write_report
from src.moderation.policy import load_policy


def main() -> None:
    setup_utf8()
    base, dcfg = load_config("base"), load_config("data")
    load_policy()  # validate

    raw = pd.read_csv(ROOT / "data/sample/smoke_sample.csv")
    df, stats = clean_dataframe(raw, dcfg, dcfg["text_col"], dcfg["label_col"])
    r = dcfg["split"]
    splits = make_splits(
        df, dcfg["label_col"], dcfg["source_col"],
        (r["train"], r["val"], r["test"]), r["holdout_sources"], base["seed"],
    )

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    Xtr = vec.fit_transform(splits["train"][dcfg["text_col"]])
    clf = LogisticRegression(max_iter=1000, random_state=base["seed"])
    clf.fit(Xtr, splits["train"][dcfg["label_col"]])

    te = splits["test"]
    probs = clf.predict_proba(vec.transform(te[dcfg["text_col"]]))
    pred = probs.argmax(axis=1)
    m = classification_metrics(te[dcfg["label_col"]], pred, [0, 1], ["CLEAN", "TOXIC"], probs)
    m["data_stats"] = stats
    path = write_report(
        "smoke_tfidf_lr", m,
        {"dataset": "smoke_sample", "split": "test", "synthetic": True, "model": "tfidf_char+LR"},
    )
    print(f"Splits: { {k: len(v) for k, v in splits.items()} }")
    print(f"Cleaning stats: {stats}")
    print(f"Wrote {path.relative_to(ROOT)} (KHÔNG dùng cho báo cáo)")


if __name__ == "__main__":
    main()
