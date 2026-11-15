"""Test cho scripts/compare.py và loader trên dữ liệu ViHOS thật (REVIEW mục 4, 6, 7)."""
import importlib.util
import json

import pytest

from src.common.config import ROOT, load_config


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(path, meta, metrics):
    path.write_text(json.dumps({"meta": meta, "metrics": metrics}, ensure_ascii=False), encoding="utf-8")


def test_compare_skips_unreportable_and_non_classification(tmp_path):
    cmp = _load_script("compare")
    real = {"model": "m", "dataset": "vihos", "split": "test", "reportable": True}
    metrics = {"n": 10, "accuracy": 0.9, "macro_f1": 0.8, "pr_auc": 0.95, "ece": 0.1,
               "per_class": {"toxic": {"f1": 0.7}}}
    _write(tmp_path / "a.json", real, metrics)
    _write(tmp_path / "b.json", {**real, "reportable": False}, metrics)
    _write(tmp_path / "c.json", real, {"n_rows": 5})  # thống kê dữ liệu, không phải metric phân loại
    assert cmp._row(tmp_path / "a.json")["accuracy"] == 0.9
    assert cmp._row(tmp_path / "b.json") is None
    assert cmp._row(tmp_path / "c.json") is None


def test_compare_table_formats_numbers_and_missing_values():
    cmp = _load_script("compare")
    rows = [{"name": "a", "model": "m", "dataset": "vihos", "split": "test", "n": 10, "accuracy": 0.87654,
             "macro_f1": None, "toxic_f1": 0.5, "pr_auc": None, "ece": 0.1}]
    table = cmp.build_table(rows)
    assert "0.8765" in table and "| - |" in table
    assert table.count("\n") == 3 and table.startswith("| Mô hình")


VIHOS_ROOT = ROOT / load_config("data")["vihos"]["root"]


@pytest.mark.skipif(not VIHOS_ROOT.exists(), reason="chưa tải ViHOS vào data/raw/vihos")
def test_vihos_real_files_have_expected_shape_and_binary_labels():
    from src.data.load_vihos import load_vihos_raw

    raw = load_vihos_raw()
    assert len(raw) == 8844 + 1106 + 1106
    assert set(raw["label"].unique()) == {0, 1}
    assert 0.40 < raw["label"].mean() < 0.60
    assert raw["text"].map(lambda t: t != "nan").all()


@pytest.mark.skipif(not VIHOS_ROOT.exists(), reason="chưa tải ViHOS vào data/raw/vihos")
def test_vihos_real_splits_reconcile_and_do_not_leak():
    from src.data.load_vihos import build_vihos_splits
    from src.data.split import assert_no_leakage

    splits, stats = build_vihos_splits()
    assert_no_leakage(splits)
    assert sum(stats["split_sizes"].values()) == stats["n_output"]
    dropped = sum(v for k, v in stats.items() if k.startswith("n_dropped"))
    assert stats["n_input"] == stats["n_output"] + dropped
    assert set(stats["loose_key_overlap"]) == {"train&val", "train&test", "val&test"}
