"""Test baseline TF-IDF + LR trên dữ liệu giả (không dùng số liệu thật)."""
import numpy as np
import pandas as pd
import pytest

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


def test_model_is_picklable_across_processes_even_when_trained_via_dash_m(tmp_path):
    """Chạy module như `python -m` (run_name khác tên thật) vẫn phải cho lớp có tên module đầy đủ."""
    import runpy
    import subprocess
    import sys

    import joblib

    ns = runpy.run_module("src.moderation.train_tfidf", run_name="__fake_main__")
    assert ns["TfidfLR"].__module__ == "__fake_main__"  # đúng tình huống gây lỗi
    cls = ns["_model_class"]()
    assert cls.__module__ == "src.moderation.train_tfidf"
    texts, labels = _toy()
    model = cls(load_config("tfidf"), 42).fit(texts, labels)
    path = tmp_path / "m.joblib"
    joblib.dump(model, path)
    code = ("import joblib,sys,pandas as pd;m=joblib.load(sys.argv[1]);"
            "print(float(m.predict_proba_toxic(pd.Series(['đồ ngu đần cút đi']))[0]))")
    r = subprocess.run([sys.executable, "-c", code, str(path)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
    assert float(r.stdout.strip()) == pytest.approx(float(model.predict_proba_toxic(pd.Series(["đồ ngu đần cút đi"]))[0]))


def test_no_training_module_reads_voz_config():
    # Quy định dự án: nhãn VOZ chỉ để phân tích. Chỉ scripts/analyze_voz.py được đọc mục `voz`.
    offenders = []
    for p in (ROOT / "src").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        if '["voz"]' in text or "raw/voz" in text or "load_voz" in text:
            offenders.append(str(p.relative_to(ROOT)))
    assert not offenders, offenders
