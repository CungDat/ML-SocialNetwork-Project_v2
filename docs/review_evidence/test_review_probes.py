"""Test thử phá cho review 2026-11-15. Đỏ = lỗi/lỗ hổng. Xem docs/REVIEW_2026-11-15.md (ID R-xx)."""
import ast
import json
import re
import shutil
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.config import ROOT, load_config
from src.data.load_vihos import to_binary_frame
from src.data.preprocess import clean_dataframe, dedup_key, normalize_text, strip_accents
from src.data.split import make_splits
from src.moderation.evaluate import (
    classification_metrics,
    expected_calibration_error,
    write_report,
)
from src.moderation.policy import load_policy, validate_policy

CFG = {"preprocess": {"min_chars": 2, "max_chars": 2000}}


def _cleanup(*paths):
    for p in paths:
        try:
            Path(p).unlink()
        except FileNotFoundError:
            pass


# ----------------------------- preprocess ------------------------------------
def test_R01_dedup_key_keeps_distinct_vietnamese_words_apart():
    keys = {dedup_key(w) for w in ["ma", "má", "mà", "mả", "mã", "mạ"]}
    assert len(keys) == 6, f"6 từ khác nghĩa bị gộp thành {len(keys)} khóa"


def test_R02_accent_only_difference_is_not_label_conflict():
    # "ói" (nôn) nhãn 1 vs "ối" (thán từ) nhãn 0: khác từ, không được loại cả nhóm
    df = pd.DataFrame({"text": ["ói", "ối", "câu khác một", "câu khác hai"], "label": [1, 0, 0, 0]})
    out, _ = clean_dataframe(df, CFG)
    assert len(out) == 4


def test_R03_emoji_or_punct_only_toxic_is_not_silently_dropped():
    df = pd.DataFrame({"text": ["🖕🖕🖕", "câu bình thường số một", "câu bình thường số hai"],
                       "label": [1, 0, 0]})
    out, stats = clean_dataframe(df, CFG)
    assert (out["label"] == 1).sum() == 1, "dòng emoji độc hại bị loại âm thầm"


def test_R04_cleaning_stats_account_for_every_dropped_row():
    df = pd.DataFrame({"text": ["🖕", "a", "ói", "ối", "giống nhau", "Giống nhau!", "bình thường"],
                       "label": [1, 0, 1, 0, 0, 0, 0]})
    out, stats = clean_dataframe(df, CFG)
    reported = sum(v for k, v in stats.items() if k.startswith("n_dropped"))
    assert stats["n_input"] - stats["n_output"] == reported, stats


def test_R05_normalize_text_nan_and_na_become_empty():
    assert normalize_text(float("nan")) == ""
    assert normalize_text(pd.NA) == ""


def test_R06_clean_dataframe_drops_nan_text_instead_of_keeping_literal_nan():
    df = pd.DataFrame({"text": [np.nan, "câu bình thường"], "label": [0, 0]})
    out, _ = clean_dataframe(df, CFG)
    assert "nan" not in out["text"].tolist()


def test_R07_vihos_loader_empty_content_not_literal_nan(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"content": [None, "ok"], "index_spans": ["[]", "[]"]}).to_csv(p, index=True)
    out = to_binary_frame(p, "content", "index_spans", "vihos")
    assert "nan" not in out["text"].tolist()


def test_R08_zero_width_characters_are_removed_before_modeling():
    assert normalize_text("đồ​ngu") == "đồngu" or "​" not in normalize_text("đồ​ngu")
    assert "﻿" not in normalize_text("﻿xin chào")


def test_R09_long_text_is_linear_time():
    s = ("a" * 1000 + " https://x.com/" + "b" * 1000 + " ") * 1000  # ~2M ký tự
    t0 = time.perf_counter()
    normalize_text(s)
    assert time.perf_counter() - t0 < 5.0


def test_R10_duplicate_prefers_holdout_source_row():
    df = pd.DataFrame({"text": ["câu trùng chính xác", "câu trùng chính xác", "câu khác biệt"],
                       "label": [0, 0, 1], "source": ["voz", "gold", "voz"]})
    out, _ = clean_dataframe(df, CFG)
    kept = out.loc[out["text"] == "câu trùng chính xác", "source"].tolist()
    assert kept == ["gold"], f"giữ bản của nguồn {kept}; gold bị rút âm thầm"


# ------------------------------- split ----------------------------------------
def _splittable(n_per_class=40, classes=(0, 1)):
    rows = [{"text": f"mẫu lớp {c} số {i} xyz{i}", "label": c, "source": "voz" if i % 2 else "gold"}
            for c in classes for i in range(n_per_class)]
    df, _ = clean_dataframe(pd.DataFrame(rows), CFG)
    return df


def test_R11_holdout_without_source_col_must_not_be_silently_ignored():
    df = _splittable()
    with pytest.raises(ValueError):
        make_splits(df, holdout_sources=["gold"], seed=1)  # quên source_col


def test_R12_split_is_invariant_to_input_row_order():
    df = _splittable()
    a = make_splits(df, seed=3)["test"]["_key"].tolist()
    shuffled = df.sample(frac=1.0, random_state=99).reset_index(drop=True)
    b = make_splits(shuffled, seed=3)["test"]["_key"].tolist()
    assert sorted(a) == sorted(b), "cùng dữ liệu + cùng seed nhưng split đổi khi đổi thứ tự dòng"


def test_R13_tiny_class_gives_actionable_error():
    df = _splittable(n_per_class=3, classes=(0, 1, 2))
    with pytest.raises(ValueError) as e:
        make_splits(df, seed=1)
    assert "lớp" in str(e.value).lower() or "class" in str(e.value).lower()
    assert "make_splits" in str(e.value) or "mỗi lớp" in str(e.value), "lỗi sklearn thô, không nói cần bao nhiêu mẫu"


# ------------------------------ evaluate --------------------------------------
def test_R14_write_report_blocks_sample_dataset_declared_real():
    p = None
    try:
        p = write_report("review_probe_sample_real", {"x": 1},
                         {"dataset": "smoke_sample", "split": "test", "synthetic": False})
        assert p.parent != ROOT / "results", "dữ liệu mẫu khai synthetic=False vẫn vào results/"
    finally:
        _cleanup(p)


def test_R15_write_report_rejects_non_bool_synthetic():
    p = None
    try:
        with pytest.raises((ValueError, TypeError)):
            p = write_report("review_probe_none", {"x": 1},
                             {"dataset": "d", "split": "test", "synthetic": None})
    finally:
        _cleanup(p, ROOT / "results" / "review_probe_none.json")


def test_R16_write_report_rejects_path_traversal_name():
    # synthetic=True ghi vào results/smoke/; "../" làm báo cáo synthetic thoát ra results/ (thư mục số liệu thật)
    escaped = ROOT / "results" / "review_probe_escape.json"
    try:
        with pytest.raises(ValueError):
            write_report("../review_probe_escape", {"x": 1},
                         {"dataset": "d", "split": "test", "synthetic": True})
    finally:
        _cleanup(escaped, ROOT / "review_probe_escape.json")


def test_R17_write_report_handles_numpy_scalars():
    p = None
    try:
        p = write_report("review_probe_np", {"n": np.int64(3), "f": np.float32(0.5)},
                         {"dataset": "d", "split": "test", "synthetic": True})
        assert json.loads(p.read_text(encoding="utf-8"))["metrics"]["n"] == 3
    finally:
        _cleanup(p, ROOT / "results" / "smoke" / "review_probe_np.json")


def test_R18_report_meta_records_code_version():
    p = write_report("review_probe_prov", {"x": 1},
                     {"dataset": "d", "split": "test", "synthetic": True})
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))["meta"]
        assert any(k in meta for k in ("git_commit", "code_version", "config_hash", "data_hash")), sorted(meta)
    finally:
        _cleanup(p)


def test_R19_macro_f1_not_deflated_by_absent_class():
    y = [0, 0, 1, 1]
    m = classification_metrics(y, y, [0, 1, 2], ["A", "B", "C"])
    assert m["macro_f1"] == pytest.approx(1.0), f"macro_f1={m['macro_f1']:.3f}: lớp vắng mặt kéo điểm xuống"


def test_R20_ece_multiclass_runs():  # đối chứng, kỳ vọng XANH
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.3, 0.2]])
    assert 0.0 <= expected_calibration_error(probs, np.array([0, 1, 2, 1])) <= 1.0


def test_R21_ece_rejects_unnormalized_probs():
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([[0.9, 0.9], [0.9, 0.9]]), np.array([0, 1]))


# ------------------------------- policy ---------------------------------------
def test_R22_policy_neutral_label_is_not_hardcoded_to_CLEAN():
    p = load_policy()
    p["labels"] = ["NORMAL", "OFFENSIVE", "HATE"]
    p["ladder"] = {"NORMAL": {"low": "REMOVE", "mid": "REMOVE", "high": "REMOVE"},
                   "OFFENSIVE": p["ladder"]["OFFENSIVE"], "HATE": p["ladder"]["HATE"]}
    with pytest.raises(ValueError):
        validate_policy(p)


def test_R23_policy_validates_strike_ordering():
    p = load_policy()
    p["strikes"].update({"warn_at": 5, "restrict_posting_at": 3, "temp_ban_at": 1})
    with pytest.raises(ValueError):
        validate_policy(p)


def test_R24_policy_hate_not_milder_than_offensive_in_same_zone():
    p = load_policy()
    p["ladder"]["OFFENSIVE"] = {"low": "REMOVE", "mid": "REMOVE", "high": "REMOVE"}
    with pytest.raises(ValueError):
        validate_policy(p)


def test_R25_policy_missing_section_raises_valueerror_not_keyerror():
    p = load_policy()
    del p["ladder"]
    with pytest.raises(ValueError):
        validate_policy(p)


def test_R26_thresholds_are_consistent_with_policy():  # đối chứng, kỳ vọng XANH
    th, pol = load_config("thresholds"), load_policy()
    assert 0 < th["default"]["low"] < th["default"]["high"] <= 1
    for lab, v in th["per_label"].items():
        assert lab in pol["labels"] and lab != "CLEAN"
        assert 0 < v["low"] < v["high"] <= 1
        assert v["high"] + th["tightened_for_new_accounts"]["delta_high"] > v["low"]


def test_R27_thresholds_config_is_consumed_by_some_code():
    users = [p for p in (ROOT / "src").rglob("*.py") if "thresholds" in p.read_text(encoding="utf-8")]
    assert users, "configs/thresholds.yaml chưa được code nào đọc (chưa có decision engine)"


def test_R28_phobert_segmenter_config_is_read_by_code():
    src = (ROOT / "src/moderation/train_phobert.py").read_text(encoding="utf-8")
    assert re.search(r'\[["\']segmenter["\']\]|\.get\(["\']segmenter["\']', src), \
        "key `segmenter` trong configs/phobert.yaml là config chết (code import cứng underthesea)"


# ---------------------------- môi trường/Windows ------------------------------
def test_R29_make_is_available_for_documented_workflow():
    assert shutil.which("make"), "CLAUDE.md/README yêu cầu `make test` nhưng `make` không có trên máy này"


def test_R30_print_literals_are_cp1252_safe_for_windows_console():
    bad = []
    for f in list((ROOT / "scripts").glob("*.py")) + list((ROOT / "src").rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        try:
                            sub.value.encode("cp1252")
                        except UnicodeEncodeError:
                            bad.append(f"{f.name}:{node.lineno}")
    assert not bad, bad


def test_R31_requirements_pinned_and_torch_declared():
    lines = [l.strip() for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    assert all("==" in l or ">=" in l for l in lines), f"chưa ghim phiên bản: {lines}"
    assert any(l.lower().startswith("torch") for l in lines), "có transformers nhưng không khai báo torch"
