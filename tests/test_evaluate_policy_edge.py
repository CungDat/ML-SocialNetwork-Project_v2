"""Biên của evaluate và policy (REVIEW F-13, F-14, F-15)."""
import copy

import numpy as np
import pytest

from src.moderation.evaluate import classification_metrics, expected_calibration_error
from src.moderation.policy import load_policy, load_thresholds, validate_policy, validate_thresholds


def test_macro_f1_ignores_absent_class():
    y = [0, 0, 1, 1]
    m = classification_metrics(y, y, [0, 1, 2], ["A", "B", "C"])
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["n_absent_classes"] == 1
    assert m["per_class"]["C"]["support"] == 0


def test_macro_f1_all_classes_present_unchanged():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0, 1], ["A", "B"])
    assert m["n_absent_classes"] == 0
    assert m["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)


def test_ece_multiclass_runs():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.5, 0.3, 0.2]])
    assert 0.0 <= expected_calibration_error(probs, np.array([0, 1, 2, 1])) <= 1.0


@pytest.mark.parametrize("bad", [
    np.array([[0.9, 0.9], [0.9, 0.9]]),
    np.array([[1.2, -0.2], [0.5, 0.5]]),
])
def test_ece_rejects_unnormalized_probs(bad):
    with pytest.raises(ValueError):
        expected_calibration_error(bad, np.array([0, 1]))


def test_ece_rejects_out_of_range_binary_and_length_mismatch():
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([0.5, 1.5]), np.array([0, 1]))
    with pytest.raises(ValueError):
        expected_calibration_error(np.array([0.5, 0.6, 0.7]), np.array([0, 1]))


def test_neutral_label_is_configurable_not_hardcoded():
    p = load_policy()
    p["neutral_label"] = "NORMAL"
    p["labels"] = ["NORMAL", "OFFENSIVE", "HATE"]
    p["ladder"] = {"NORMAL": {"low": "REMOVE", "mid": "REMOVE", "high": "REMOVE"},
                   "OFFENSIVE": p["ladder"]["OFFENSIVE"], "HATE": p["ladder"]["HATE"]}
    with pytest.raises(ValueError):
        validate_policy(p)


def test_neutral_label_must_exist():
    p = load_policy()
    p["neutral_label"] = "KHONG_CO"
    with pytest.raises(ValueError, match="neutral_label"):
        validate_policy(p)


def test_strike_ordering_is_validated():
    p = load_policy()
    p["strikes"].update({"warn_at": 5, "restrict_posting_at": 3, "temp_ban_at": 1})
    with pytest.raises(ValueError, match="tăng dần"):
        validate_policy(p)


def test_heavier_label_cannot_be_milder_in_same_zone():
    p = load_policy()
    p["ladder"]["OFFENSIVE"] = {"low": "REMOVE", "mid": "REMOVE", "high": "REMOVE"}
    with pytest.raises(ValueError):
        validate_policy(p)


def test_decision_section_matches_binary_model_plus_rule_design():
    d = load_policy()["decision"]
    assert d["model_output"] == "binary_toxic" and d["gate"] == "p_toxic"
    assert d["default_toxic_label"] == "OFFENSIVE" and d["rule_labels"] == ["HATE"]


@pytest.mark.parametrize("mutate", [
    lambda d: d.update(default_toxic_label="CLEAN"),
    lambda d: d.update(default_toxic_label="KHONG_CO"),
    lambda d: d.update(rule_labels=[]),
    lambda d: d.update(rule_labels=["CLEAN"]),
    lambda d: d.update(rule_labels=["OFFENSIVE", "HATE"]),  # trùng default_toxic_label
    lambda d: d.update(gate="argmax_label"),
    lambda d: d.update(model_output="three_class"),
    lambda d: d.pop("rule_labels"),
])
def test_invalid_decision_section_is_rejected(mutate):
    p = load_policy()
    mutate(p["decision"])
    with pytest.raises(ValueError):
        validate_policy(p)


@pytest.mark.parametrize("section", ["ladder", "labels", "actions", "strikes", "decision"])
def test_missing_section_raises_valueerror(section):
    p = load_policy()
    del p[section]
    with pytest.raises(ValueError, match="thiếu"):
        validate_policy(p)


def test_default_thresholds_are_consistent_with_policy():
    load_thresholds()


def test_threshold_validation_rejects_bad_values():
    pol = load_policy()
    base = {"status": "placeholder", "default": {"low": 0.5, "high": 0.9}, "per_label": {},
            "tightened_for_new_accounts": {"delta_high": -0.05}}
    validate_thresholds(base, pol)
    for mutate in (
        lambda t: t.pop("status"),
        lambda t: t.update(status="final"),
        lambda t: t["default"].update(low=0.95),
        lambda t: t["default"].update(high=1.5),
        lambda t: t["per_label"].update(CLEAN={"low": 0.1, "high": 0.2}),
        lambda t: t["per_label"].update(NHAN_LA={"low": 0.1, "high": 0.2}),
        lambda t: t["tightened_for_new_accounts"].update(delta_high=0.05),   # tài khoản mới không được nới
        lambda t: t["tightened_for_new_accounts"].update(delta_high=-0.45),  # default.high 0,9-0,45 <= low 0,5
        lambda t: t["per_label"].update(HATE={"low": 0.9, "high": 0.92}) or t["tightened_for_new_accounts"].update(delta_high=-0.1),
    ):
        t = copy.deepcopy(base)
        mutate(t)
        with pytest.raises(ValueError):
            validate_thresholds(t, pol)
