"""Slice 3.1: scorer TF-IDF phải đồng nhất tiền xử lý và hiệu chỉnh với pipeline offline."""
import copy
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.common.config import ROOT, load_config
from src.data.preprocess import normalize_text
from src.moderation.calibrate import TemperatureScaler, probs_to_logits
from src.moderation.decision import DecisionEngine
from src.moderation.rules import load_rules
from services.moderation.factory import build_service
from services.moderation.scorer import TfidfScorer
from services.moderation.service import ModerationService
from services.moderation.store import Store

RAW = ["Chào @an xem http://x.vn đi", "ngooooo quá​ đi", "ĐỒ   NGỐC", "hôm nay trời đẹp", "🖕"]


def offline(model, temperature, texts):
    cal = load_config("calibration")
    scaler = TemperatureScaler(tuple(cal["temperature"]["bounds"]))
    scaler.temperature = temperature
    return scaler.transform(probs_to_logits(model.predict_proba_toxic(pd.Series(texts)), cal["logit_eps"]))


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    """Mô hình nhỏ trên dữ liệu giả, chỉ để kiểm tra cơ chế nạp."""
    from src.moderation.train_tfidf import TfidfLR

    cfg = copy.deepcopy(load_config("tfidf"))
    for part in ("char", "word"):
        cfg["features"][part]["min_df"] = 1
    texts = pd.Series(["đồ ngốc", "ngốc quá đi", "trời đẹp", "chào bạn nhé"] * 3)
    model = TfidfLR(cfg, 0).fit(texts, pd.Series([1, 1, 0, 0] * 3))
    d = tmp_path_factory.mktemp("art")
    joblib.dump(model, d / "m.joblib")
    (d / "cal.json").write_text(json.dumps({"metrics": {"temperature": 0.6}}), encoding="utf-8")
    return model, d


def load(d, **kw):
    cal = load_config("calibration")
    args = dict(model_path=d / "m.joblib", calibration_path=d / "cal.json", model_version="toy",
                preprocess_cfg=load_config("data")["preprocess"], bounds=tuple(cal["temperature"]["bounds"]),
                logit_eps=cal["logit_eps"])
    args.update(kw)
    return TfidfScorer.load(**args)


def test_scorer_applies_training_preprocessing_and_temperature(toy):
    model, d = toy
    s = load(d)
    cleaned = [normalize_text(t, load_config("data")["preprocess"]) for t in RAW]
    assert cleaned != RAW  # nếu không thì test này không kiểm tra được gì
    np.testing.assert_allclose([s.score(t) for t in RAW], offline(model, 0.6, cleaned), rtol=0, atol=1e-12)
    assert s.temperature == 0.6 and len(s.model_sha256) == 64 and s.model_version == "toy"


@pytest.mark.parametrize("payload", ["{}", '{"metrics": {"temperature": 0}}', "not json"])
def test_scorer_rejects_bad_calibration(toy, tmp_path, payload):
    _, d = toy
    (tmp_path / "c.json").write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        load(d, calibration_path=tmp_path / "c.json")


@pytest.mark.parametrize("content", [None, b"not a pickle"])
def test_factory_starts_degraded_when_model_cannot_load(tmp_path, content):
    path = tmp_path / "bad.joblib"
    if content is not None:
        path.write_bytes(content)
    svc = build_service(db_path=tmp_path / "s.sqlite3", model_path=path)
    r = svc.moderate("c1", "chào bạn")
    assert r["degraded"] and r["trace"]["fallback_reason"] == "scorer_unavailable"


def test_default_database_location_is_git_ignored():
    path = load_config("service")["db"]["path"]
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert path.split("/")[0] + "/" in ignored


def _have_real_artifacts():
    v = load_config("data")["vihos"]
    return ((ROOT / load_config("tfidf")["output"]["model_path"]).exists()
            and all((ROOT / v["root"] / f).exists() for f in v["files"]))


@pytest.mark.skipif(not _have_real_artifacts(), reason="cần mô hình TF-IDF và dữ liệu ViHOS trên máy")
def test_service_matches_offline_pipeline_on_vihos_test(tmp_path):
    from src.data.load_vihos import build_vihos_splits

    texts = build_vihos_splits()[0]["test"]["text"].tolist()
    # chỉ định mô hình mặc định: máy có thể đã promote bản khác
    real = build_service(db_path=tmp_path / "unused.sqlite3",
                         model_path=ROOT / load_config("tfidf")["output"]["model_path"])
    assert real.scorer is not None
    p_off = offline(joblib.load(ROOT / load_config("tfidf")["output"]["model_path"]), real.scorer.temperature, texts)
    np.testing.assert_allclose([real.scorer.score(t) for t in texts], p_off, rtol=0, atol=1e-12)

    class Cached:
        model_version, model_sha256, temperature = real.scorer.model_version, "0" * 64, real.scorer.temperature
        table = dict(zip(texts, p_off))

        def score(self, text):
            return float(self.table[text])

    engine, rules = DecisionEngine.from_config(), load_rules()
    svc = ModerationService(engine, rules, "x", Cached(), Store(tmp_path / "p.sqlite3"), load_config("service"))
    for i, (t, p) in enumerate(list(zip(texts, p_off))[:200]):
        want = engine.decide_text(t, float(p), rules)
        got = svc.moderate(f"c{i}", t)
        assert got["trace"].get("original_action", got["action"]) == want.action and got["label"] == want.label
