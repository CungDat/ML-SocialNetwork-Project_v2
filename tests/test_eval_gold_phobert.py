"""Đánh giá PhoBERT trên gold dev mà không đổi mô hình của service; tên file không được mạo danh TF-IDF."""
from __future__ import annotations

import pytest

import scripts.eval_gold as eval_gold
import scripts.threshold_report as threshold_report
from tests.test_week6 import Scorer, gold_csv


class Phobert(Scorer):
    model_version = "phobert_fake"


def patch(module, tmp_path, monkeypatch):
    reports, asked = {}, []
    monkeypatch.setattr(module, "write_report", lambda n, m, meta: reports.__setitem__(n, {"metrics": m, "meta": meta}))
    gold_csv(tmp_path / "gold_dev.csv")
    monkeypatch.setattr(module, "gold_path", lambda s: tmp_path / f"gold_{s}.csv")
    monkeypatch.setattr(module, "load_active_scorer", lambda kind=None: asked.append(kind) or Phobert())
    return reports, asked


def test_phobert_gold_evaluation_uses_its_own_file_names(tmp_path, monkeypatch):
    reports, asked = patch(eval_gold, tmp_path, monkeypatch)
    assert eval_gold.main(["--split", "dev", "--model", "phobert"]) == 0
    assert asked == ["phobert"]
    assert set(reports) == {"phobert_gold_dev", "pipeline_phobert_gold_dev"}
    assert reports["phobert_gold_dev"]["meta"]["model"] == "phobert"
    assert reports["pipeline_phobert_gold_dev"]["meta"]["model_version"] == "phobert_fake"


def test_phobert_is_never_evaluated_on_gold_test_by_accident(tmp_path, monkeypatch):
    reports, _ = patch(eval_gold, tmp_path, monkeypatch)
    assert eval_gold.main(["--split", "test", "--model", "phobert"]) == 2
    assert not reports


def test_phobert_threshold_curve_does_not_overwrite_the_tfidf_one(tmp_path, monkeypatch):
    reports, asked = patch(threshold_report, tmp_path, monkeypatch)
    assert threshold_report.main(["--model", "phobert"]) == 0
    assert asked == ["phobert"] and set(reports) == {"threshold_curve_phobert_gold_dev"}


def test_unknown_model_is_rejected():
    with pytest.raises(SystemExit):
        eval_gold.main(["--split", "dev", "--model", "xyz"])


def test_when_the_service_runs_phobert_results_are_not_labelled_tfidf(tmp_path, monkeypatch):
    reports, _ = patch(eval_gold, tmp_path, monkeypatch)
    monkeypatch.setattr(eval_gold, "active_kind", lambda: "phobert")
    assert eval_gold.main(["--split", "dev"]) == 0
    assert set(reports) == {"phobert_gold_dev", "rules_gold_dev", "pipeline_phobert_gold_dev"}
    assert reports["pipeline_phobert_gold_dev"]["meta"]["model"] == "phobert+calibration+decision"
