"""Tuần 6: đánh giá trên gold, đường precision/recall, cổng chất lượng, prevalence, proactive rate, bảng báo cáo, CI.

Mọi dữ liệu "gold" ở đây là dữ liệu GIẢ cho test, không phải nhãn vàng.
"""
import copy
import json
import secrets

import numpy as np
import pandas as pd
import pytest
import yaml

import scripts.build_report as build_report
import scripts.eval_gold as eval_gold
import scripts.prevalence as prevalence_script
import scripts.quality_gate as quality_gate
import scripts.threshold_report as threshold_report
from scripts.compare import extract_cell
from src.common.config import ROOT, load_config
from src.moderation.ops import proactive_summary, prevalence_estimate, threshold_curve, wilson_interval
from tests.test_service_core import FakeScorer, make


# --- đánh giá trên gold ------------------------------------------------------------

def gold_csv(path, rows=None):
    rows = rows or [("đồ ngốc quá", "OFFENSIVE"), ("trời đẹp ghê", "CLEAN"), ("bọn bắc kỳ cút đi", "HATE"),
                    ("chào bạn nhé", "CLEAN")]
    pd.DataFrame({"id": range(len(rows)), "text": [t for t, _ in rows], "label": [y for _, y in rows]}).to_csv(
        path, index=False, encoding="utf-8")
    return path


class Scorer:
    model_version, temperature = "fake", 1.0

    def score(self, text):
        return 0.95 if ("ngốc" in text or "cút" in text) else 0.05


def run_gold(tmp_path, monkeypatch, split="dev", *argv, rows=None):
    reports = {}
    monkeypatch.setattr(eval_gold, "write_report",
                        lambda n, m, meta: reports.__setitem__(n, {"metrics": m, "meta": {**meta, "reportable": True}}))
    gold = gold_csv(tmp_path / f"gold_{split}.csv", rows)
    monkeypatch.setattr(eval_gold, "gold_path", lambda s: tmp_path / f"gold_{s}.csv")
    monkeypatch.setattr(eval_gold, "load_active_scorer", lambda: Scorer())
    monkeypatch.setattr(eval_gold, "active_kind", lambda: "tfidf")
    return eval_gold.main(["--split", split, *argv]), reports, gold


def test_gold_evaluation_writes_files_the_comparison_table_understands(tmp_path, monkeypatch):
    code, reports, _ = run_gold(tmp_path, monkeypatch)
    assert code == 0 and set(reports) == {"tfidf_gold_dev", "rules_gold_dev", "pipeline_gold_dev"}
    compare = load_config("compare")
    for system in compare["systems"]:
        name = system["files"]["gold_dev"]
        if name in reports:
            cell = extract_cell(reports[name], system.get("view"))
            assert cell and cell["n"] == 4, name
    assert reports["tfidf_gold_dev"]["metrics"]["accuracy"] == 1.0
    assert all(r["meta"]["dataset"] == "gold" and r["meta"]["synthetic"] is False for r in reports.values())
    assert reports["pipeline_gold_dev"]["meta"]["thresholds_status"] == load_config("thresholds")["status"]


def test_gold_test_needs_the_final_flag(tmp_path, monkeypatch):
    code, reports, _ = run_gold(tmp_path, monkeypatch, "test")
    assert code == 2 and not reports
    code, reports, _ = run_gold(tmp_path, monkeypatch, "test", "--final")
    assert code == 0 and "tfidf_gold_test" in reports


@pytest.mark.parametrize("rows", [[("x", "??")], [("abc", "CLEAN")]])
def test_bad_or_one_class_gold_is_reported_not_guessed(tmp_path, monkeypatch, rows):
    code, reports, _ = run_gold(tmp_path, monkeypatch, rows=rows)
    assert (code == 1 and not reports) if rows[0][1] == "??" else code == 0


def test_without_gold_nothing_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(eval_gold, "write_report", lambda *a, **k: pytest.fail("không được ghi"))
    monkeypatch.setattr(eval_gold, "gold_path", lambda s: tmp_path / "no.csv")
    assert eval_gold.main(["--split", "dev"]) == 1


# --- đường ngưỡng: người chọn, script không chọn -----------------------------------------

def test_threshold_curve_matches_hand_count():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    [low, high] = threshold_curve(y, p, [0.3, 0.7], [0.5])
    assert (low["tp"], low["fp"], low["fn"], low["tn"]) == (2, 1, 0, 1)
    assert low["recall"] == 1.0 and low["precision"] == pytest.approx(2 / 3)
    assert (high["tp"], high["fp"]) == (1, 0) and high["precision_at_prevalence"]["0.5"] == 1.0
    assert "chosen" not in json.dumps([low, high])


def test_threshold_report_uses_dev_only(tmp_path, monkeypatch):
    reports = {}
    monkeypatch.setattr(threshold_report, "write_report", lambda n, m, meta: reports.update(name=n, m=m) or tmp_path)
    gold_csv(tmp_path / "gold_dev.csv")
    monkeypatch.setattr(threshold_report, "gold_path", lambda s: tmp_path / f"gold_{s}.csv")
    monkeypatch.setattr(threshold_report, "load_active_scorer", lambda: Scorer())
    assert threshold_report.main([]) == 0 and reports["name"] == "threshold_curve_gold_dev"
    assert len(reports["m"]["curve"]) == len(load_config("quality")["curve"]["thresholds"])
    source = (ROOT / "scripts" / "threshold_report.py").read_text(encoding="utf-8")
    assert 'gold_path("test")' not in source


# --- cổng chất lượng ----------------------------------------------------------------------

def result_file(folder, name, acc_recall=(0.9, 0.9)):
    recall_toxic, recall_clean = acc_recall
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"meta": {"reportable": True}, "metrics": {
        "n": 100, "accuracy": 0.9, "macro_f1": 0.9,
        "per_class": {"toxic": {"recall": recall_toxic, "f1": 0.9}, "clean": {"recall": recall_clean, "f1": 0.9}}}}),
        encoding="utf-8")


def gate_cfg(**minimums):
    cfg = copy.deepcopy(load_config("quality"))
    cfg["gate"].update({"model": "tfidf", "min_macro_f1": None, "min_recall_toxic": None, "max_fpr": None, **minimums})
    return cfg


@pytest.mark.parametrize("minimums,have_file,require,code", [
    ({}, True, False, 0), ({}, True, True, 2), ({"min_macro_f1": 0.8}, False, False, 0),
    ({"min_macro_f1": 0.8}, False, True, 2), ({"min_macro_f1": 0.8}, True, True, 0),
    ({"min_macro_f1": 0.95}, True, False, 1), ({"min_recall_toxic": 0.95}, True, False, 1),
    ({"max_fpr": 0.05}, True, False, 1),
])
def test_quality_gate(tmp_path, monkeypatch, capsys, minimums, have_file, require, code):
    if have_file:
        result_file(tmp_path / "r", "tfidf_gold_test")
    monkeypatch.setattr(quality_gate, "load_cfg", lambda: gate_cfg(**minimums))
    monkeypatch.setattr(quality_gate, "results_dir", lambda: tmp_path / "r")
    assert quality_gate.main(["--require"] if require else []) == code
    out = capsys.readouterr()
    if code == 0 and (not minimums or not have_file):
        assert "BỎ QUA" in out.out


def test_shipped_gate_holds_the_minimums_the_author_chose():
    gate = load_config("quality")["gate"]  # người dùng chốt 2026-12-07
    assert gate["split"] == "gold_test"
    assert (gate["min_macro_f1"], gate["min_recall_toxic"], gate["max_fpr"]) == (None, 0.5, 0.15)


# --- prevalence + proactive rate --------------------------------------------------------------

def test_wilson_interval_known_values():
    low, high = wilson_interval(10, 100, 0.95)
    assert (low, high) == (pytest.approx(0.0552, abs=1e-3), pytest.approx(0.1744, abs=1e-3))
    assert wilson_interval(0, 50, 0.95)[0] == 0.0
    with pytest.raises(ValueError):
        wilson_interval(1, 0, 0.95)


def test_prevalence_needs_every_sampled_row_labelled_by_a_person():
    cfg = load_config("gold")
    df = pd.DataFrame({"case_id": [1, 2, 3, 4], "text": list("abcd"),
                       "label": ["CLEAN", "HATE", "CLEAN", "OFFENSIVE"]})
    m = prevalence_estimate(df, cfg, 0.95)
    assert m["n"] == 4 and m["n_violating"] == 2 and m["prevalence"] == 0.5 and m["low"] < 0.5 < m["high"]
    for bad in (df.assign(label=["CLEAN", "", "CLEAN", "HATE"]), df.assign(label="??"), df.head(0)):
        with pytest.raises(ValueError):
            prevalence_estimate(bad, cfg, 0.95)


def test_proactive_rate_counts_what_the_system_caught_before_any_user_report(tmp_path):
    svc = make(tmp_path, FakeScorer(0.97))
    caught = svc.moderate("a", "máy bắt được")["case_id"]
    svc.scorer.p = 0.01
    missed = svc.moderate("b", "máy bỏ sót")["case_id"]
    fine = svc.moderate("c", "bình thường")["case_id"]
    assert svc.queue()["total"] == 1
    n_reopen = svc.cfg["reports"]["reopen_threshold"]
    for i in range(n_reopen):
        svc.report_content(missed, "người dùng báo cáo", f"u{i}")
    assert svc.queue()["total"] == 2, "báo cáo đưa nội dung đã cho qua vào hàng đợi"
    svc.review(caught, "REMOVE", "OFFENSIVE", "r", "m")
    svc.review(missed, "REMOVE", "OFFENSIVE", "r", "m")
    s = svc.ops_summary()
    assert (s["restricted_by_moderator"], s["restricted_found_by_machine"]) == (2, 1)
    assert s["user_reports"] == n_reopen and s["proactive_rate"] == 0.5
    for i in range(n_reopen - 1):
        assert svc.report_content(fine, "x", f"u{i}")["status"] == "closed"
    assert svc.report_content(fine, "x", f"u{n_reopen - 1}")["status"] == "open"
    svc.review(fine, "ALLOW", "CLEAN", "ổn", "m")
    assert svc.ops_summary()["restricted_by_moderator"] == 2
    assert svc.report_content(fine, "lại báo", "u_after")["status"] == "resolved"


def test_overturned_removals_do_not_count_in_proactive_rate(tmp_path):
    svc = make(tmp_path, FakeScorer(0.97))
    kept = svc.moderate("a", "vi phạm thật")["case_id"]
    wrong = svc.moderate("b", "gỡ nhầm")["case_id"]
    for cid in (kept, wrong):
        svc.review(cid, "REMOVE", "OFFENSIVE", "r", "m")
    svc.resolve_appeal(svc.appeal(wrong, "nhầm")["id"], "overturned", "m2", "đúng là nhầm")
    s = svc.ops_summary()
    assert (s["restricted_by_moderator"], s["restricted_found_by_machine"]) == (1, 1)


def test_proactive_rate_is_undefined_without_restrictions():
    assert proactive_summary(0, 0, 3)["proactive_rate"] is None


def test_prevalence_sample_and_report_endpoints(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from services.moderation.app import create_app

    token = secrets.token_hex(16)
    auth = {"Authorization": f"Bearer {token}"}
    svc = make(tmp_path, FakeScorer(0.01))
    for i in range(30):
        svc.moderate(f"c{i}", f"nội dung {i}")
    client = TestClient(create_app(svc, token))
    for url in ("/export/sample?n=5&seed=1", "/export/ops"):
        assert client.get(url).status_code == 401
    a = client.get("/export/sample?n=5&seed=1", headers=auth).json()["items"]
    assert a == client.get("/export/sample?n=5&seed=1", headers=auth).json()["items"] and len(a) == 5
    assert a != client.get("/export/sample?n=5&seed=2", headers=auth).json()["items"]
    assert set(a[0]) == {"case_id", "text"}
    assert client.post("/cases/1/report", json={"reporter_id": "u1", "reason": "spam"}).status_code == 201
    assert client.post("/cases/999/report", json={"reporter_id": "u1", "reason": "x"}).status_code == 404
    path = tmp_path / "sample.csv"
    prevalence_script.write_sample(a, path)
    df = pd.read_csv(path, encoding="utf-8", keep_default_na=False)
    assert list(df.columns) == ["case_id", "text", "label"] and (df["label"] == "").all()
    with pytest.raises(FileExistsError):
        prevalence_script.write_sample(a, path)
    monkeypatch.setattr(prevalence_script, "write_report", lambda *a, **k: pytest.fail("chưa gán nhãn"))
    assert prevalence_script.main(["compute", "--file", str(path)]) == 1


# --- bảng báo cáo ------------------------------------------------------------------------------

def test_report_tables_copy_numbers_from_result_files_only(tmp_path):
    out = tmp_path / "report"
    assert build_report.main(["--out", str(out)]) == 0
    text = (out / "tables.md").read_text(encoding="utf-8")
    tfidf = json.loads((ROOT / "results" / "tfidf_vihos_test.json").read_text(encoding="utf-8"))["metrics"]
    assert f"{tfidf['accuracy']:.4f}" in text and f"{tfidf['macro_f1']:.4f}" in text
    sections = text.split("\n## ")
    simulated = [s for s in sections if "newsfeed" in s.lower() or "/rank" in s]
    assert simulated and all("MÔ PHỎNG" in s.splitlines()[0] for s in simulated)
    figures = sorted(p.name for p in (out / "figures").glob("*.png"))
    assert "reliability_tfidf.png" in figures and any(f.startswith("mo_phong_") for f in figures)


def test_report_with_missing_results_says_so_instead_of_failing(tmp_path):
    (tmp_path / "empty").mkdir()
    out = tmp_path / "report"
    assert build_report.main(["--results", str(tmp_path / "empty"), "--out", str(out)]) == 0
    assert "chưa có" in (out / "tables.md").read_text(encoding="utf-8")


# --- CI + tài liệu -----------------------------------------------------------------------------

def test_ci_runs_lint_tests_gate_and_builds_the_image():
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    steps = " ".join(s.get("run", "") for job in ci["jobs"].values() for s in job["steps"])
    for needed in ("tasks.py lint", "tasks.py test", "scripts/quality_gate.py", "docker compose build"):
        assert needed in steps, needed
    assert "secrets." not in (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
