"""Hợp đồng của write_report (REVIEW F-12): số liệu báo cáo không thể bị lẫn dữ liệu tổng hợp."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.common.config import ROOT
from src.moderation.evaluate import write_report

OK_META = {"dataset": "d", "split": "test", "synthetic": True}
SMOKE = ROOT / "results" / "smoke"


@pytest.fixture
def cleanup():
    created: list[Path] = []
    yield created
    for p in created:
        p.unlink(missing_ok=True)


def test_sample_dataset_declared_real_is_rejected():
    for ds in ("smoke_sample", "sample", "Synthetic"):
        with pytest.raises(ValueError):
            write_report("contract_sample_real", {"x": 1}, {"dataset": ds, "split": "t", "synthetic": False})
    assert not (ROOT / "results" / "contract_sample_real.json").exists()


@pytest.mark.parametrize("value", [None, 0, 1, "False", "true"])
def test_synthetic_must_be_bool(value):
    with pytest.raises(ValueError):
        write_report("contract_non_bool", {"x": 1}, {"dataset": "d", "split": "t", "synthetic": value})
    assert not (ROOT / "results" / "contract_non_bool.json").exists()


@pytest.mark.parametrize("name", ["../escape", "a/b", "a\\b", "..", "", ".hidden", "x y", "a..b"])
def test_bad_report_names_are_rejected(name):
    with pytest.raises(ValueError):
        write_report(name, {"x": 1}, OK_META)


def test_traversal_cannot_move_synthetic_report_into_results():
    with pytest.raises(ValueError):
        write_report("../contract_escape", {"x": 1}, OK_META)
    assert not (ROOT / "results" / "contract_escape.json").exists()


def test_numpy_values_are_serialized(cleanup):
    p = write_report("contract_numpy", {"n": np.int64(3), "f": np.float32(0.5), "a": np.arange(3)}, OK_META)
    cleanup.append(p)
    m = json.loads(p.read_text(encoding="utf-8"))["metrics"]
    assert m == {"n": 3, "f": 0.5, "a": [0, 1, 2]}


def test_meta_records_code_and_config_version(cleanup):
    p = write_report("contract_prov", {"x": 1}, OK_META)
    cleanup.append(p)
    meta = json.loads(p.read_text(encoding="utf-8"))["meta"]
    assert len(meta["config_sha256"]) == 64
    assert "git_commit" in meta and "git_dirty" in meta
    assert meta["reportable"] is False and meta["seed"] == 42


def test_real_report_is_reportable_and_vietnamese_roundtrips(cleanup):
    p = write_report("contract_real_vi", {"ghi_chú": "độc hại"},
                     {"dataset": "vihos", "split": "test", "synthetic": False})
    cleanup.append(p)
    assert p.parent == ROOT / "results"
    payload = json.loads(p.read_text(encoding="utf-8"))
    assert payload["meta"]["reportable"] is True and payload["metrics"]["ghi_chú"] == "độc hại"


def test_missing_provenance_still_rejected():
    with pytest.raises(ValueError):
        write_report("contract_missing", {}, {"dataset": "d"})
