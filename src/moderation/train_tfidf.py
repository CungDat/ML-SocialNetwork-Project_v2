"""Baseline TF-IDF (char + word n-gram) + Logistic Regression trên ViHOS.

Chạy: python -m src.moderation.train_tfidf
Ghi: models/tfidf_vihos.joblib (git-ignored) và results/tfidf_vihos_test.json qua write_report.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.common.config import ROOT, load_config
from src.common.console import setup_utf8
from src.data.load_vihos import build_vihos_splits
from src.moderation.evaluate import classification_metrics, write_report

LABELS = [0, 1]
NAMES = ["clean", "toxic"]


def build_vectorizers(cfg: dict) -> tuple[TfidfVectorizer, TfidfVectorizer]:
    f = cfg["features"]
    char = TfidfVectorizer(
        analyzer=f["char"]["analyzer"],
        ngram_range=tuple(f["char"]["ngram_range"]),
        min_df=f["char"]["min_df"],
        max_features=f["char"]["max_features"],
        sublinear_tf=True,
    )
    word = TfidfVectorizer(
        analyzer=f["word"]["analyzer"],
        ngram_range=tuple(f["word"]["ngram_range"]),
        min_df=f["word"]["min_df"],
        max_features=f["word"]["max_features"],
        sublinear_tf=True,
    )
    return char, word


class TfidfLR:
    """Gói vectorizer + LR để lưu/tải một lần."""

    def __init__(self, cfg: dict, seed: int):
        self.char, self.word = build_vectorizers(cfg)
        m = cfg["model"]
        self.clf = LogisticRegression(
            C=m["C"],
            class_weight=m["class_weight"],
            max_iter=m["max_iter"],
            solver=m["solver"],
            random_state=seed,
        )

    def _x(self, texts, fit: bool):
        if fit:
            xc = self.char.fit_transform(texts)
            xw = self.word.fit_transform(texts)
        else:
            xc = self.char.transform(texts)
            xw = self.word.transform(texts)
        return hstack([xc, xw]).tocsr()

    def fit(self, texts: pd.Series, labels: pd.Series) -> "TfidfLR":
        self.clf.fit(self._x(texts, fit=True), labels.to_numpy())
        return self

    def predict_proba_toxic(self, texts: pd.Series) -> np.ndarray:
        return self.clf.predict_proba(self._x(texts, fit=False))[:, 1]


def _model_class() -> type:
    """Luôn trả lớp theo tên module đầy đủ. Chạy bằng `python -m` thì TfidfLR ở đây thuộc `__main__`,
    pickle sẽ ghi `__main__.TfidfLR` và mô hình không nạp lại được từ nơi khác."""
    return importlib.import_module("src.moderation.train_tfidf").TfidfLR


def main() -> None:
    setup_utf8()
    cfg = load_config("tfidf")
    seed = int(load_config("base")["seed"])
    splits, _ = build_vihos_splits()
    train, test = splits["train"], splits["test"]

    model = _model_class()(cfg, seed).fit(train["text"], train["label"])
    probs = model.predict_proba_toxic(test["text"])
    preds = (probs >= 0.5).astype(int)  # ngưỡng cuối do người chọn, không phải số liệu tối ưu
    metrics = classification_metrics(
        test["label"], preds, LABELS, NAMES, probs=probs
    )

    model_path = ROOT / cfg["output"]["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    out = write_report(
        cfg["output"]["report_name"],
        metrics,
        meta={
            "dataset": cfg["dataset"],
            "split": "test",
            "synthetic": False,
            "model": "tfidf_char_word_lr",
            "threshold": 0.5,
            "model_path": str(Path(cfg["output"]["model_path"])),
        },
    )
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
