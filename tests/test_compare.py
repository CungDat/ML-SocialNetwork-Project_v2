"""Bảng so sánh (Slice 2.5). Dùng file JSON giả trong tmp_path (không phải kết quả thật, không ghi vào results/)."""
import importlib.util
import json

import pytest

from src.common.config import ROOT, load_config


def _cmp():
    spec = importlib.util.spec_from_file_location("scripts_compare", ROOT / "scripts" / "compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CMP = _cmp()
CFG = load_config("compare")


def classification(n=100, acc=0.9, tox_recall=0.8, cln_recall=0.95, **extra):
    return {"n": n, "accuracy": acc, "macro_f1": 0.88, "pr_auc": 0.95, "ece": 0.07,
            "per_class": {"clean": {"recall": cln_recall, "f1": 0.9}, "toxic": {"recall": tox_recall, "f1": 0.86}},
            **extra}


def confusion(tp=80, fp=5, fn=20, tn=95):
    return {"evaluated": True, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def write(d, name, metrics, reportable=True, **meta):
    (d / f"{name}.json").write_text(json.dumps(
        {"meta": {"dataset": "vihos", "split": "test", "reportable": reportable, **meta}, "metrics": metrics},
        ensure_ascii=False), encoding="utf-8")


# --------------------------------- precision@p -----------------------------------
@pytest.mark.parametrize("tpr,tnr,p,expected", [
    (0.9, 0.9, 0.5, 0.9), (0.9, 0.9, 0.1, 0.5), (1.0, 1.0, 0.05, 1.0), (0.5, 0.5, 0.2, 0.2),
])
def test_precision_at_prevalence_known_values(tpr, tnr, p, expected):
    assert CMP.precision_at_prevalence(tpr, tnr, p) == pytest.approx(expected)


def test_precision_at_prevalence_undefined_cases_and_monotonicity():
    assert CMP.precision_at_prevalence(0.0, 1.0, 0.1) is None
    assert CMP.precision_at_prevalence(0.9, 0.9, 0.0) == 0.0
    vals = [CMP.precision_at_prevalence(0.86, 0.87, p) for p in (0.01, 0.05, 0.1, 0.5)]
    assert vals == sorted(vals)  # prevalence càng thấp, precision càng thấp


# --------------------------------- extract_cell ----------------------------------
def test_extract_classification_shape():
    c = CMP.extract_cell({"meta": {"reportable": True}, "metrics": classification()})
    assert c["n"] == 100 and c["recall_toxic"] == 0.8 and c["recall_clean"] == 0.95 and c["toxic_f1"] == 0.86
    assert c["pr_auc"] == 0.95 and c["thresholds_status"] is None


def test_extract_confusion_shape_computes_derived_metrics_exactly():
    c = CMP.extract_cell({"meta": {"reportable": True}, "metrics": confusion(80, 5, 20, 95)})
    assert c["n"] == 200 and c["accuracy"] == pytest.approx(175 / 200)
    assert c["toxic_f1"] == pytest.approx(160 / 185) and c["recall_toxic"] == 0.8
    assert c["recall_clean"] == pytest.approx(0.95)
    f1_clean = 190 / (190 + 20 + 5)
    assert c["macro_f1"] == pytest.approx((160 / 185 + f1_clean) / 2)
    assert c["pr_auc"] is None and c["ece"] is None


def test_extract_nested_view_and_status():
    payload = {"meta": {"reportable": True, "thresholds_status": "placeholder"},
               "metrics": {"any_action": confusion(), "hard_action": confusion(10, 1, 90, 99)}}
    assert CMP.extract_cell(payload, "hard_action")["recall_toxic"] == pytest.approx(0.1)
    assert CMP.extract_cell(payload, "any_action")["thresholds_status"] == "placeholder"
    assert CMP.extract_cell(payload, "khong_co") is None


def test_extract_rejects_unreportable_unevaluated_and_unknown_shapes():
    assert CMP.extract_cell({"meta": {"reportable": False}, "metrics": classification()}) is None
    assert CMP.extract_cell({"meta": {"reportable": True}, "metrics": {"evaluated": False, "reason": "x"}}) is None
    assert CMP.extract_cell({"meta": {"reportable": True}, "metrics": {**confusion(), "evaluated": False}}) is None
    assert CMP.extract_cell({"meta": {"reportable": True}, "metrics": {"n_rows": 5}}) is None
    assert CMP.extract_cell({"meta": {}, "metrics": classification()}) is None


# --------------------------------- build_report ----------------------------------
def test_missing_cells_are_listed_with_reasons_and_available_cells_are_shown(tmp_path):
    write(tmp_path, "tfidf_vihos_test", classification(n=321, acc=0.8123))
    rep = CMP.build_report(tmp_path, CFG)
    assert "| TF-IDF + LR | ViHOS test | 321 | 0.8123 |" in rep
    assert "**PhoBERT** trên **ViHOS test**: chưa có file kết quả PhoBERT" in rep
    assert "**Rule** trên **ViHOS test**: chưa có file kết quả" in rep
    assert "**TF-IDF + LR** trên **Gold test**: test vàng chưa gán" in rep
    assert "| PhoBERT | ViHOS test |" not in rep  # ô thiếu không xuất hiện trong bảng số
    # Thứ tự ưu tiên lý do: riêng của hệ thống cho tập > lý do của tập > mặc định của hệ thống
    assert "**PhoBERT** trên **Gold test**: test vàng chưa gán" in rep  # lý do của tập thắng mặc định hệ thống
    assert "**Rule** trên **Gold dev**: test vàng chưa gán" in rep
    assert "**Rule** trên **ViHOS test**: chưa có file kết quả" in rep  # không có lý do tập cho vihos_test -> mặc định hệ thống


def test_reason_disappears_when_the_result_file_appears(tmp_path):
    write(tmp_path, "phobert_vihos_test", classification(n=77))
    rep = CMP.build_report(tmp_path, CFG)
    assert "| PhoBERT | ViHOS test | 77 |" in rep
    assert "**PhoBERT** trên **ViHOS test**" not in rep


def test_unreportable_file_is_treated_as_missing_with_its_own_reason(tmp_path):
    write(tmp_path, "tfidf_vihos_test", classification(), reportable=False)
    rep = CMP.build_report(tmp_path, CFG)
    assert "**TF-IDF + LR** trên **ViHOS test**: file có nhưng không phải kết quả reportable" in rep
    assert "| TF-IDF + LR | ViHOS test |" not in rep


def test_placeholder_thresholds_warn_and_chosen_thresholds_do_not(tmp_path):
    metrics = {"any_action": confusion(), "hard_action": confusion(10, 1, 90, 99)}
    write(tmp_path, "pipeline_vihos_test", metrics, thresholds_status="placeholder")
    rep = CMP.build_report(tmp_path, CFG)
    assert "Pipeline TF-IDF (mọi hành động khác ALLOW) ⚠" in rep and "Ngưỡng chưa chọn trên gold" in rep
    write(tmp_path, "pipeline_vihos_test", metrics, thresholds_status="chosen_on_gold")
    rep2 = CMP.build_report(tmp_path, CFG)
    assert "⚠" not in rep2 and "Ngưỡng chưa chọn trên gold" not in rep2
    assert "| Pipeline TF-IDF (REVIEW hoặc REMOVE) | ViHOS test |" in rep2


def test_tfidf_row_shows_calibrated_ece_from_the_calibration_report(tmp_path):
    write(tmp_path, "tfidf_vihos_test", classification())
    write(tmp_path, "calibration_tfidf_vihos", {"test_eval": {"after": {"ece_positive_class": 0.0123}}})
    rep = CMP.build_report(tmp_path, CFG)
    assert "| 0.0700 | 0.0123 |" in rep
    only = tmp_path / "x"
    only.mkdir()
    write(only, "tfidf_vihos_test", classification())
    assert "| 0.0700 | - |" in CMP.build_report(only, CFG)


def test_prevalence_table_matches_formula_for_each_row(tmp_path):
    write(tmp_path, "tfidf_vihos_test", classification(tox_recall=0.9, cln_recall=0.9))
    rep = CMP.build_report(tmp_path, CFG)
    row = next(line for line in rep.splitlines() if line.startswith("| TF-IDF + LR | ViHOS test | 0.9000 |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    for value, p in zip(cells[4:], CFG["prevalences"]):
        assert value == f"{CMP.precision_at_prevalence(0.9, 0.9, p):.4f}"
    assert "ước tính" in rep and "không phải đo trực tiếp" in rep


def test_adversarial_section_present_with_signed_deltas_or_pointer_when_missing(tmp_path):
    assert "Chưa có kết quả adversarial" in CMP.build_report(tmp_path, CFG)
    kind = lambda drop, fpr: {"recall": 0.8 - drop, "fpr": fpr, "in_scope": True, "recall_drop": drop, "fpr_change": 0.0}
    side = {"unperturbed": {"recall": 0.8, "fpr": 0.1}, "n_toxic": 9, "n_clean": 8,
            "per_kind": {"dot_sep": kind(0.2, 0.1), "case_mix": kind(0.0, 0.1)}}
    write(tmp_path, "adversarial_models_vihos",
          {"p_word": 0.6, "seed": 42, "raw_input": side, "rule_normalized_input_joined": side})
    rep = CMP.build_report(tmp_path, CFG)
    assert "| dot_sep | trong phạm vi | 0.6000 | -0.2000 |" in rep
    assert "| case_mix | trong phạm vi | 0.8000 | +0.0000 |" in rep and "-0.0000" not in rep
    assert "n độc hại = 9, n sạch = 8" in rep


def test_report_is_deterministic_and_appendix_lists_only_reportable(tmp_path):
    write(tmp_path, "tfidf_vihos_test", classification(n=10))
    write(tmp_path, "tfidf_other_test", classification(n=20), reportable=False)
    a = CMP.build_report(tmp_path, CFG)
    assert a == CMP.build_report(tmp_path, CFG)
    appendix = a.split("## Phụ lục")[1]
    assert "| 10 |" in appendix and "| 20 |" not in appendix


def test_empty_results_dir_still_builds_a_report_with_everything_missing(tmp_path):
    rep = CMP.build_report(tmp_path, CFG)
    assert "_Chưa có ô nào có số liệu._" in rep and rep.count("\n- **") == len(CFG["systems"]) * len(CFG["sets"])


# --------------------------------- cấu hình --------------------------------------
def test_compare_config_is_consistent():
    set_ids = [s["id"] for s in CFG["sets"]]
    sys_ids = [s["id"] for s in CFG["systems"]]
    assert len(set(set_ids)) == len(set_ids) and len(set(sys_ids)) == len(sys_ids)
    for s in CFG["systems"]:
        assert set(s["files"]) == set(set_ids), s["id"]
        assert s.get("view") in (None, "any_action", "hard_action")
    assert all(0 < p < 1 for p in CFG["prevalences"])
    assert set(CFG["set_reasons"]) <= set(set_ids)


@pytest.mark.skipif(not (ROOT / "results" / "tfidf_vihos_test.json").exists(), reason="chưa có kết quả thật")
def test_real_report_traces_numbers_back_to_results_files():
    results = ROOT / "results"
    rep = CMP.build_report(results, CFG)
    real = json.loads((results / "tfidf_vihos_test.json").read_text(encoding="utf-8"))["metrics"]
    assert f"| TF-IDF + LR | ViHOS test | {real['n']} | {real['accuracy']:.4f} |" in rep
