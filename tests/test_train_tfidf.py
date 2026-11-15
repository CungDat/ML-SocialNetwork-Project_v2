"""Test baseline TF-IDF + LR trên dữ liệu giả (không dùng số liệu thật)."""
import numpy as np
import pandas as pd

from src.common.config import ROOT, load_config
from src.moderation.train_tfidf import TfidfLR


def _toy(n=60):
    toxic = [f"đồ ngu đần {i} cút đi" for i in range(n)]
    clean = [f"hôm nay trời đẹp quá {i} đi chơi" for i in range(n)]
    texts = pd.Series(toxic + clean)
    labels = pd.Series([1] * n + [0] * n)
    return texts, labels


def test_fit_predict_separates_toy_classes():
    cfg = load_config("tfidf")
    texts, labels = _toy()
    model = TfidfLR(cfg, seed=42).fit(texts, labels)
    probs = model.predict_proba_toxic(pd.Series(["đồ ngu đần cút đi", "trời đẹp quá đi chơi"]))
    assert probs.shape == (2,)
    assert probs[0] > probs[1]
    assert np.all((probs >= 0) & (probs <= 1))


def test_deterministic_with_seed():
    cfg = load_config("tfidf")
    texts, labels = _toy()
    a = TfidfLR(cfg, seed=7).fit(texts, labels).predict_proba_toxic(texts)
    b = TfidfLR(cfg, seed=7).fit(texts, labels).predict_proba_toxic(texts)
    assert np.allclose(a, b)


def test_no_training_module_reads_voz_config():
    # Quy định dự án: nhãn VOZ chỉ để phân tích. Chỉ scripts/analyze_voz.py được đọc mục `voz`.
    offenders = []
    for p in (ROOT / "src").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        if '["voz"]' in text or "raw/voz" in text or "load_voz" in text:
            offenders.append(str(p.relative_to(ROOT)))
    assert not offenders, offenders
