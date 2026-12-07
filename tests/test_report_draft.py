"""Nháp báo cáo: mọi con số điền từ results/, mẫu không gõ tay số đo, thiếu số thì lỗi."""
import json
import re
import shutil

import pytest

import scripts.build_report as build_report
from src.common.config import ROOT

TEMPLATE = ROOT / "docs" / "report" / "draft_template.md"


def test_template_contains_no_typed_metrics_and_says_it_is_a_draft():
    text = TEMPLATE.read_text(encoding="utf-8")
    prose = re.sub(r"\{\{[^{}]+\}\}", "", text)  # đường dẫn trong chỗ điền được phép chứa "0.05"
    assert not re.findall(r"\b0[.,]\d{2,}\b", prose)
    assert "AI soạn" in text and "cổng chất lượng không đạt" in text and "MÔ PHỎNG" in text


def test_every_placeholder_is_filled_from_the_committed_results():
    out = build_report.render_template(TEMPLATE.read_text(encoding="utf-8"), ROOT / "results")
    assert "{{" not in out and "}}" not in out
    tfidf = json.loads((ROOT / "results" / "tfidf_vihos_test.json").read_text(encoding="utf-8"))["metrics"]
    assert f"{tfidf['accuracy']:.4f}" in out


def test_numbers_follow_the_result_files(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"metrics": {"x": {"y": [0.5, {"0.05": 0.25}]}, "n": 7, "t": 12.34}}),
                                     encoding="utf-8")
    assert build_report.render_template("{{a|x.y.0}} {{a|x.y.1.0.05}} {{a|n|d}} {{a|t|ms}}", tmp_path) == \
        "0.5000 0.2500 7 12.3"


@pytest.mark.parametrize("bad", ["{{missing|x}}", "{{a|nope}}", "{{a|n|zzz}}"])
def test_missing_numbers_are_errors_not_blanks(tmp_path, bad):
    (tmp_path / "a.json").write_text(json.dumps({"metrics": {"n": 1}}), encoding="utf-8")
    with pytest.raises(ValueError):
        build_report.render_template(bad, tmp_path)


def test_report_command_writes_the_draft_and_skips_it_when_results_are_missing(tmp_path):
    out = tmp_path / "r"
    assert build_report.main(["--out", str(out)]) == 0
    assert "{{" not in (out / "report_draft.md").read_text(encoding="utf-8")
    (tmp_path / "empty").mkdir()
    assert build_report.main(["--results", str(tmp_path / "empty"), "--out", str(tmp_path / "e")]) == 0
    assert not (tmp_path / "e" / "report_draft.md").exists()
