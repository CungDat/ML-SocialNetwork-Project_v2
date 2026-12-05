"""Các script sinh số liệu (trước đây phủ 0%). Dữ liệu giả trong tmp; write_report bị chặn để không ghi results/."""
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from src.moderation.decision import DecisionEngine
from src.moderation.policy import load_policy
from tests.fixed_thresholds import FIXED
from src.common.config import ROOT, load_config
from src.moderation.policy import load_policy
from src.moderation.rules import RuleSet


def load(name):
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def capture(mod, monkeypatch):
    reports = {}

    def fake(name, metrics, meta):
        json.dumps(metrics, default=float)  # phải serialize được
        reports[name] = (metrics, meta)
        return ROOT / "results" / f"{name}.json"

    monkeypatch.setattr(mod, "write_report", fake)
    return reports


def frame(rows):
    return pd.DataFrame(rows, columns=["text", "label"])


def fake_splits():
    toxic = [(f"nói xyz đi số {i}", 1) for i in range(6)]
    clean = [(f"trời đẹp quá số {i}", 0) for i in range(6)]
    return {
        "train": frame(toxic + clean),
        "val": frame(toxic[:3] + clean[:3]),
        "test": frame(toxic[:4] + clean[:4]),
    }, {"n_output": 26}


def rules(words=("xyz",)):
    cfg = {"normalization": load_config("rules")["normalization"], "whitelist": [],
           "rules": [{"id": f"r{i}", "label": "HATE", "pattern": w} for i, w in enumerate(words)]}
    return RuleSet.from_config(cfg, load_policy())


class FakeModel:
    def predict_proba_toxic(self, texts):
        return np.array([0.97 if "xyz" in t else 0.03 for t in texts])


# ------------------------------------------------------------------ analyze_voz
def test_analyze_voz_counts_across_chunks(tmp_path, monkeypatch):
    mod = load("analyze_voz")
    reports = capture(mod, monkeypatch)
    p = tmp_path / "voz.csv"
    pd.DataFrame({"texts": ["ab", "abcd", None, "abcdef", "a"], "labels": [0, 1, 0, 0, 1],
                  "probs": [0.95, 0.85, 0.15, 0.05, 0.99]}).to_csv(p, index=False, encoding="utf-8")
    monkeypatch.setattr(mod, "load_config", lambda n: {"voz": {"path": str(p), "chunksize": 2,
                                                               "columns": {"text": "texts", "label": "labels",
                                                                           "prob": "probs"}}})
    mod.main()
    m, meta = reports["voz_analysis"]
    assert m["n_rows"] == 5 and m["n_missing_text"] == 1
    assert m["label_counts"] == {"0": 3, "1": 2} and m["positive_rate"] == pytest.approx(0.4)
    assert m["text_length_chars"] == {"mean": pytest.approx(13 / 5), "max": 6}
    assert sum(m["probs_hist_by_label"]["0"]) == 3 and m["probs_hist_by_label"]["1"][9] == 1
    assert meta["purpose"] == "analysis_only_no_training" and meta["synthetic"] is False


def test_analyze_voz_missing_file_is_clear(tmp_path, monkeypatch):
    mod = load("analyze_voz")
    capture(mod, monkeypatch)
    monkeypatch.setattr(mod, "load_config", lambda n: {"voz": {"path": str(tmp_path / "no.csv"), "chunksize": 2,
                                                               "columns": {}}})
    with pytest.raises(FileNotFoundError, match="VOZ"):
        mod.main()


# ------------------------------------------------------------- build_vihos_splits
def test_build_vihos_splits_reports_per_split_rates(monkeypatch):
    mod = load("build_vihos_splits")
    reports = capture(mod, monkeypatch)
    monkeypatch.setattr(mod, "build_vihos_splits", fake_splits)
    mod.main()
    m, meta = reports["vihos_splits"]
    assert m["per_split"]["train"] == {"n": 12, "n_positive": 6, "positive_rate": 0.5}
    assert m["per_split"]["test"]["n"] == 8 and meta["dataset"] == "vihos"


# ------------------------------------------------------------------ rule_evidence
def test_rule_evidence_uses_train_and_val_never_test(monkeypatch):
    mod = load("rule_evidence")
    reports = capture(mod, monkeypatch)
    splits, stats = fake_splits()
    splits["test"] = frame([("chỉ có trong test klmn", 1)])
    monkeypatch.setattr(mod, "build_vihos_splits", lambda: (splits, stats))
    monkeypatch.setattr(mod, "load_rules", lambda: rules(("xyz", "klmn")))
    mod.main()
    m, meta = reports["rule_evidence_vihos"]
    assert set(m) == {"train", "val"} and "test untouched" in meta["split"]
    assert m["train"]["by_rule"]["r0"] == {"hits": 6, "on_toxic": 6, "on_clean": 0}
    assert m["train"]["by_rule"]["r1"]["hits"] == 0 and m["val"]["precision_any_rule"] == 1.0


def test_rule_evidence_writes_nothing_without_rules(monkeypatch, capsys):
    mod = load("rule_evidence")
    reports = capture(mod, monkeypatch)
    monkeypatch.setattr(mod, "load_rules", lambda: rules(()))
    mod.main()
    assert reports == {} and "no rules" in capsys.readouterr().out


# ----------------------------------------------------------------- eval_adversarial
@pytest.mark.parametrize("words,expected", [
    ((), {"adversarial_models_vihos"}),
    (("xyz",), {"adversarial_models_vihos", "rules_vihos_test", "adversarial_rules_carriers"}),
])
def test_eval_adversarial_reports_and_synthetic_flags(monkeypatch, words, expected):
    mod = load("eval_adversarial")
    reports = capture(mod, monkeypatch)
    monkeypatch.setattr(mod, "build_vihos_splits", fake_splits)
    monkeypatch.setattr(mod, "_tfidf_predict", lambda: FakeModel().predict_proba_toxic)
    monkeypatch.setattr(mod, "load_rules", lambda: rules(words))
    mod.main()
    assert set(reports) == expected
    m, meta = reports["adversarial_models_vihos"]
    assert meta["synthetic"] is False and m["raw_input"]["unperturbed"] == {"recall": 1.0, "fpr": 0.0}
    assert m["raw_input"]["per_kind"]["dot_sep"]["recall"] < 1.0
    if words:
        assert reports["rules_vihos_test"][1]["synthetic"] is False
        assert reports["adversarial_rules_carriers"][1]["synthetic"] is True  # câu dẫn tổng hợp -> smoke


# ------------------------------------------------------------------- eval_pipeline
def pipeline_env(tmp_path, monkeypatch, calibration=True, model=True):
    import joblib

    mod = load("eval_pipeline")
    reports = capture(mod, monkeypatch)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    if model:
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "tfidf_vihos.joblib").write_bytes(b"x")
    if calibration:
        (tmp_path / "results").mkdir()
        (tmp_path / "results" / "calibration_tfidf_vihos.json").write_text(
            json.dumps({"metrics": {"temperature": 2.0}}), encoding="utf-8")
    monkeypatch.setattr(joblib, "load", lambda path: FakeModel())
    monkeypatch.setattr(mod, "build_vihos_splits", fake_splits)
    engine = DecisionEngine(load_policy(), {**FIXED, "status": load_config("thresholds")["status"]})
    monkeypatch.setattr(mod.DecisionEngine, "from_config", classmethod(lambda cls: engine))
    return mod, reports


def test_eval_pipeline_applies_temperature_and_records_status(tmp_path, monkeypatch):
    mod, reports = pipeline_env(tmp_path, monkeypatch)
    mod.main()
    m, meta = reports["pipeline_vihos_test"]
    assert meta["temperature"] == 2.0 and meta["thresholds_status"] == load_config("thresholds")["status"]
    # T=2 kéo 0,97 về ~0,85: vẫn trên ngưỡng low nhưng dưới high -> không có REVIEW
    assert m["any_action"]["tp"] == 4 and m["hard_action"]["tp"] == 0


@pytest.mark.parametrize("kw,msg", [({"calibration": False}, "calibrate"), ({"model": False}, "train_tfidf")])
def test_eval_pipeline_missing_prerequisite_is_clear(tmp_path, monkeypatch, kw, msg):
    mod, _ = pipeline_env(tmp_path, monkeypatch, **kw)
    with pytest.raises(FileNotFoundError, match=msg):
        mod.main()


# --------------------------------------------------------------------------- smoke
def test_smoke_runs_on_sample_and_is_marked_synthetic(monkeypatch, capsys):
    mod = load("smoke")
    reports = capture(mod, monkeypatch)
    mod.main()
    m, meta = reports["smoke_tfidf_lr"]
    assert meta["synthetic"] is True and meta["dataset"] == "smoke_sample"
    assert m["data_stats"]["n_input"] == 40 and "Splits" in capsys.readouterr().out
