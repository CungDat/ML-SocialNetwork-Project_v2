"""Chọn ngưỡng trên ViHOS val theo tiêu chí khai báo trước. Không phải gold; trạng thái phải nói rõ điều đó."""
import copy

import numpy as np
import pytest
import yaml

import scripts.choose_thresholds as choose
from src.common.config import ROOT, load_config
from src.moderation.policy import load_policy, validate_thresholds
from src.moderation.selection import SelectionError, select_band, smallest_threshold

CFG = load_config("quality")["selection"]


def test_smallest_threshold_meeting_precision_by_hand():
    y = np.array([0, 1, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.5, 0.7, 0.9])
    grid = [0.05, 0.3, 0.45, 0.6, 0.8]
    assert smallest_threshold(y, p, grid, 0.7) == 0.3          # >=0.3: 3/4
    assert smallest_threshold(y, p, grid, 1.0) == 0.6          # >=0.6: 2/2
    with pytest.raises(SelectionError):
        smallest_threshold(y, np.zeros(5), [0.5], 0.5)


def test_band_is_ordered_and_leaves_room_for_the_new_account_delta():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=4000)
    y = (rng.uniform(size=4000) < p).astype(int)
    band = select_band(y, p, CFG, delta_high=-0.05)
    assert 0 < band["low"] < band["high"] <= 1 and band["high"] - 0.05 > band["low"]
    with pytest.raises(SelectionError):
        select_band(y, p, {**CFG, "high_min_precision": CFG["low_min_precision"]}, delta_high=-0.05)


def test_selection_never_reads_test_or_gold():
    source = (ROOT / "scripts" / "choose_thresholds.py").read_text(encoding="utf-8")
    for forbidden in ('["test"]', "gold_path", "load_gold", 'load_config("gold")'):
        assert forbidden not in source, forbidden


def test_apply_writes_a_valid_file_that_says_where_the_numbers_came_from(tmp_path):
    base = load_config("thresholds")
    path = tmp_path / "t.yaml"
    choose.write_thresholds(path, base, {"low": 0.31, "high": 0.77})
    text = path.read_text(encoding="utf-8")
    new = yaml.safe_load(text)
    validate_thresholds(new, load_policy())
    assert new["status"] == "chosen_on_val" and new["default"] == {"low": 0.31, "high": 0.77}
    assert new["per_label"]["OFFENSIVE"] == new["default"] and new["per_label"]["HATE"] == base["per_label"]["HATE"]
    assert "KHÔNG phải test vàng" in text and "HATE" in text


def test_shipped_thresholds_claim_gold_only_with_human_gold_evidence():
    from src.common.config import ROOT

    if load_config("thresholds")["status"] != "chosen_on_gold":
        return
    for name in ("gold_agreement", "gold_split", "threshold_curve_gold_dev"):
        assert (ROOT / "results" / f"{name}.json").exists(), name
    assert load_config("service")["placeholder_cap"]["allow_auto_remove"] is False


def test_val_chosen_thresholds_still_cannot_auto_remove(tmp_path):
    from tests.test_service_core import FakeScorer, make

    r = make(tmp_path, FakeScorer(0.99), status="chosen_on_val").moderate("c", "đồ xyzzy")
    assert r["action"] == "REVIEW" and r["trace"]["override_reason"] == "thresholds_not_from_gold"


def test_comparison_table_keeps_warning_for_val_thresholds(tmp_path):
    from scripts.compare import build_report
    from tests.test_compare import write

    metrics = {"any_action": {"tp": 1, "fp": 0, "fn": 0, "tn": 1}, "hard_action": {"tp": 1, "fp": 0, "fn": 0, "tn": 1}}
    write(tmp_path, "pipeline_vihos_test", metrics, thresholds_status="chosen_on_val")
    text = build_report(tmp_path, load_config("compare"))
    assert "⚠" in text and "ViHOS val" in text
