"""Slice 4.3: so sánh, cổng chất lượng, promote, rollback, service nạp theo con trỏ. Dữ liệu giả cho test."""
import json

import pandas as pd
import pytest

from src.common.config import load_config
from src.moderation import registry
from src.moderation.decision import DecisionEngine
from src.moderation.promotion import PromotionError, compare, gate, gate_dataset
from src.moderation.rules import load_rules
from scripts import promote as promote_script
from services.moderation.factory import build_service
from tests.test_retrain import clean_code, record, run, splits, write_export  # noqa: F401 (fixture dùng chung)

CFG = load_config("feedback")


class TableScorer:
    def __init__(self, table, default=0.1):
        self.table, self.default = table, default

    def score(self, text):
        return self.table.get(text, self.default)


# --- so sánh + cổng --------------------------------------------------------------

def test_compare_reports_metric_deltas_and_changed_decisions():
    texts, labels = ["a độc", "b độc", "c lành", "d lành"], [1, 1, 0, 0]
    active = TableScorer({"a độc": 0.97, "b độc": 0.97})
    cand = TableScorer({"a độc": 0.97, "b độc": 0.1, "x ngoài": 0.97})
    r = compare(active, cand, texts, labels, DecisionEngine.from_config(), load_rules(), ["x ngoài", "c lành"])
    assert r["gate_set"]["n"] == 4 and r["gate_set"]["decisions_changed"] == 1
    assert r["gate_set"]["active"]["macro_f1"] == 1.0 > r["gate_set"]["candidate"]["macro_f1"]
    assert r["gate_set"]["macro_f1_delta"] < 0
    assert r["feedback_texts"] == {"n": 2, "decisions_changed": 1}
    assert "accuracy" not in r and "độc" not in json.dumps(r, ensure_ascii=False)


@pytest.mark.parametrize("delta,passed", [(0.2, True), (0.0, True), (-0.004, True), (-0.005, True), (-0.006, False)])
def test_gate_allows_only_a_small_drop(delta, passed):
    report = {"gate_set": {"macro_f1_delta": delta}}
    assert gate(report, 0.005)[0] is passed


def test_gate_uses_val_without_gold_and_never_test(tmp_path):
    name, texts, labels = gate_dataset(splits(), tmp_path / "gold_dev.csv", manifest={})
    assert name == "val" and texts == splits()["val"]["text"].tolist()


def test_gate_prefers_gold_dev(tmp_path):
    gold = tmp_path / "gold_dev.csv"
    pd.DataFrame({"id": [1, 2, 3], "text": ["x", "y", "z"], "label": ["CLEAN", "OFFENSIVE", "HATE"]}).to_csv(
        gold, index=False, encoding="utf-8")
    manifest = {"data": {"n_feedback_added": 0}, "summary": {"excluded_eval_sources": []}}
    assert gate_dataset(splits(), gold, manifest) == ("gold_dev", ["x", "y", "z"], [0, 1, 1])


def test_candidate_trained_before_gold_existed_cannot_be_gated_on_it(tmp_path):
    gold = tmp_path / "gold_dev.csv"
    pd.DataFrame({"id": [1], "text": ["x"], "label": ["CLEAN"]}).to_csv(gold, index=False, encoding="utf-8")
    stale = {"data": {"n_feedback_added": 3}, "summary": {"excluded_eval_sources": ["vihos_val", "vihos_test"]}}
    with pytest.raises(PromotionError, match="retrain"):
        gate_dataset(splits(), gold, stale)
    fresh = {"data": {"n_feedback_added": 3}, "summary": {"excluded_eval_sources": ["gold_dev.csv"]}}
    assert gate_dataset(splits(), gold, fresh)[0] == "gold_dev"


@pytest.mark.parametrize("bad", [{"id": [1], "text": ["x"], "label": ["??"]}, {"id": [1], "noidung": ["x"]}, {}])
def test_broken_gold_is_an_error_not_a_fallback(tmp_path, bad):
    pd.DataFrame(bad or {"id": [], "text": [], "label": []}).to_csv(tmp_path / "g.csv", index=False, encoding="utf-8")
    with pytest.raises(PromotionError):
        gate_dataset(splits(), tmp_path / "g.csv", {"data": {"n_feedback_added": 0}, "summary": {}})


# --- con trỏ + rollback ------------------------------------------------------------

def two_bundles(tmp_path):
    a = run(tmp_path)["path"].name
    p = write_export(tmp_path / "fb", "a", [record(1, "câu phản hồi mới", "HATE")])
    b = run(tmp_path, [p])["path"].name
    return tmp_path / "reg", a, b


def test_no_pointer_means_default_model(tmp_path):
    assert registry.active_id(tmp_path) is None


def test_activate_and_rollback_walk_history(tmp_path):
    reg, a, b = two_bundles(tmp_path)
    registry.activate(reg, a)
    registry.activate(reg, b)
    assert registry.active_id(reg) == b
    assert registry.rollback(reg) == a and registry.active_id(reg) == a
    assert registry.rollback(reg) is None and registry.active_id(reg) is None
    with pytest.raises(registry.BundleError, match="rollback"):
        registry.rollback(reg)


@pytest.mark.parametrize("bad", ["../x", "tfidf-xyz", "tfidf-000000000000", ""])
def test_cannot_activate_unknown_or_malformed_id(tmp_path, bad):
    reg, *_ = two_bundles(tmp_path)
    with pytest.raises(registry.BundleError):
        registry.activate(reg, bad)
    assert registry.active_id(reg) is None


def test_cannot_activate_or_roll_back_to_a_tampered_bundle(tmp_path):
    reg, a, b = two_bundles(tmp_path)
    registry.activate(reg, a)
    registry.activate(reg, b)
    (reg / a / registry.MODEL_FILE).write_bytes(b"x")
    with pytest.raises(registry.BundleError):
        registry.rollback(reg)
    assert registry.active_id(reg) == b
    with pytest.raises(registry.BundleError):
        registry.activate(reg, a)


@pytest.mark.parametrize("content", ["not json", "{}", '{"active": "../../x", "history": []}'])
def test_corrupt_pointer_is_an_error(tmp_path, content):
    (tmp_path / registry.POINTER_FILE).write_text(content, encoding="utf-8")
    with pytest.raises(registry.BundleError):
        registry.active_id(tmp_path)


# --- service nạp theo con trỏ ----------------------------------------------------

def test_service_loads_the_active_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("MODERATION_SCORER_KIND", "tfidf")  # registry chỉ chứa TF-IDF
    reg, a, _ = two_bundles(tmp_path)
    registry.activate(reg, a)
    svc = build_service(db_path=tmp_path / "s.sqlite3", registry_dir=reg)
    assert svc.scorer.model_version == a and svc.health()["model_version"] == a
    r = svc.moderate("c1", "chào bạn")
    assert not r["degraded"] and r["trace"]["model_version"] == a


@pytest.mark.parametrize("damage", ["model", "pointer", "missing"])
def test_service_never_falls_back_silently_when_active_bundle_is_bad(tmp_path, damage, monkeypatch):
    monkeypatch.setenv("MODERATION_SCORER_KIND", "tfidf")
    reg, a, _ = two_bundles(tmp_path)
    registry.activate(reg, a)
    if damage == "model":
        (reg / a / registry.MODEL_FILE).write_bytes(b"x")
    elif damage == "pointer":
        (reg / registry.POINTER_FILE).write_text("{", encoding="utf-8")
    else:
        (reg / a / registry.MANIFEST_FILE).unlink()
    svc = build_service(db_path=tmp_path / "s.sqlite3", registry_dir=reg)
    assert svc.scorer is None and svc.health()["model"] == "degraded"


# --- lệnh ------------------------------------------------------------------------

def command(tmp_path, monkeypatch, *argv, active=0.97, cand=0.97):
    reports = []
    monkeypatch.setattr(promote_script, "write_report", lambda n, m, meta: reports.append((n, m, meta)))
    monkeypatch.setattr(promote_script, "build_vihos_splits", lambda: (splits(), {}))
    monkeypatch.setattr(promote_script, "gold_dev_path", lambda: tmp_path / "no_gold.csv")
    monkeypatch.setattr(promote_script, "export_texts", lambda: [])
    toxic = set(splits()["val"].query("label == 1")["text"])

    def scorers(reg, candidate):
        return (TableScorer({t: active for t in toxic}), TableScorer({t: cand for t in toxic}))

    monkeypatch.setattr(promote_script, "load_pair", scorers)
    return promote_script.main(["--registry", str(tmp_path / "reg"), *argv]), reports


def test_without_yes_nothing_changes(tmp_path, monkeypatch):
    reg, a, _ = two_bundles(tmp_path)
    code, [(name, metrics, meta)] = command(tmp_path, monkeypatch, a)
    assert code == 0 and registry.active_id(reg) is None
    assert name == f"promotion_{a}" and meta["split"] == "val" and meta["synthetic"] is False
    assert metrics["gate_passed"] is True and metrics["activated"] is False


def test_yes_activates_when_gate_passes(tmp_path, monkeypatch):
    reg, a, _ = two_bundles(tmp_path)
    code, [(_, metrics, _)] = command(tmp_path, monkeypatch, a, "--yes")
    assert code == 0 and registry.active_id(reg) == a and metrics["activated"] is True


def test_gate_failure_blocks_promotion_even_with_yes(tmp_path, monkeypatch):
    reg, a, _ = two_bundles(tmp_path)
    code, [(_, metrics, _)] = command(tmp_path, monkeypatch, a, "--yes", cand=0.01)
    assert code == 3 and registry.active_id(reg) is None and metrics["gate_passed"] is False


def test_demo_candidate_needs_explicit_permission(tmp_path, monkeypatch):
    p = write_export(tmp_path / "fb", "d", [record(1, "câu demo mới", "HATE")], demo=True)
    demo = run(tmp_path, [p], demo=True)["path"].name
    code, reports = command(tmp_path, monkeypatch, demo, "--yes")
    assert code == 2 and not reports and registry.active_id(tmp_path / "reg") is None
    code, [(_, _, meta)] = command(tmp_path, monkeypatch, demo, "--yes", "--allow-demo")
    assert code == 0 and meta["synthetic"] is True and registry.active_id(tmp_path / "reg") == demo


def test_rollback_command_needs_yes_and_skips_the_gate(tmp_path, monkeypatch):
    reg, a, b = two_bundles(tmp_path)
    registry.activate(reg, a)
    registry.activate(reg, b)
    assert command(tmp_path, monkeypatch, "--rollback")[0] == 0 and registry.active_id(reg) == b
    code, reports = command(tmp_path, monkeypatch, "--rollback", "--yes")
    assert code == 0 and registry.active_id(reg) == a and not reports


@pytest.mark.parametrize("argv", [[], ["tfidf-000000000000"], ["../etc"]])
def test_bad_command_changes_nothing(tmp_path, monkeypatch, argv):
    reg, *_ = two_bundles(tmp_path)
    code, reports = command(tmp_path, monkeypatch, *argv, "--yes")
    assert code in (1, 2) and not reports and registry.active_id(reg) is None


def test_promotion_margin_is_configured_and_task_exists():
    from src.common.config import ROOT

    assert 0 <= CFG["promotion"]["max_macro_f1_drop"] < 0.05
    assert '"promote"' in (ROOT / "tasks.py").read_text(encoding="utf-8")
