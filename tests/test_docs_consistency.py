"""Tài liệu phải khớp mã: đường dẫn được nhắc phải tồn tại, không còn lệnh cũ, đủ model card và data card."""
import re

import pytest

from src.common.config import ROOT

DOCS = [ROOT / "README.md", ROOT / "docs" / "QUY_TAC_DU_AN.md", ROOT / "docs" / "PLAN_6_TUAN.md",
        *sorted((ROOT / "docs" / "specs").glob("*.md")), *sorted((ROOT / "docs" / "model_cards").glob("*.md")),
        *sorted((ROOT / "docs" / "data_cards").glob("*.md"))]
PATH_RE = re.compile(r"`((?:src|scripts|configs|docs|results|notebooks|tests)/[A-Za-z0-9_./-]+\.(?:py|yaml|md|json|ipynb))`")
# File chỉ xuất hiện sau khi người dùng làm việc tay hoặc ở sprint sau
PLANNED = {"configs/rules.yaml"}


def rel(p):
    return p.relative_to(ROOT).as_posix()


@pytest.mark.parametrize("doc", DOCS, ids=rel)
def test_referenced_paths_exist(doc):
    # results/smoke/ bị git-ignore nên không có trong bản clone sạch (CI)
    missing = sorted({m for m in PATH_RE.findall(doc.read_text(encoding="utf-8"))
                      if m not in PLANNED and not m.startswith("results/smoke/") and not (ROOT / m).exists()})
    assert not missing, missing


@pytest.mark.parametrize("doc", DOCS, ids=rel)
def test_no_make_test_instructions_on_windows(doc):
    assert "make test" not in doc.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["tfidf", "phobert"])
def test_model_card_exists_points_to_results_and_has_no_typed_metrics(name):
    text = (ROOT / "docs" / "model_cards" / f"{name}.md").read_text(encoding="utf-8")
    assert f"results/{name}_vihos_test.json" in text and f"results/calibration_{name}_vihos.json" in text
    typed = re.findall(r"\b0[.,]\d{3,}\b", text)
    assert not typed, f"model card không gõ tay số liệu (docs/QUY_TAC_DU_AN.md quy tắc 1): {typed}"


@pytest.mark.parametrize("name", ["vihos", "voz_hsd", "gold"])
def test_data_card_exists(name):
    assert (ROOT / "docs" / "data_cards" / f"{name}.md").exists()


def test_decision_engine_spec_status_is_current():
    text = (ROOT / "docs" / "specs" / "sprint2_decision_engine.md").read_text(encoding="utf-8")
    assert "Chưa có code decision engine" not in text and "bản nháp chờ duyệt" not in text


def test_readme_documents_the_reproduction_commands():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "python tasks.py results" in text and "scripts/make_colab_bundle.py" in text
