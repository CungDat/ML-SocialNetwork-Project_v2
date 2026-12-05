"""Đánh giá pipeline (Slice 2.5): đếm đúng, hai mức gắn cờ, phân bố hành động, tính xác định."""
import copy

import numpy as np
import pytest

from src.moderation.decision import DecisionEngine
from src.moderation.pipeline_eval import evaluate_pipeline
from src.moderation.policy import load_policy
from src.moderation.rules import RuleSet
from tests.fixed_thresholds import FIXED

POLICY = load_policy()
TH = copy.deepcopy(FIXED)
ENGINE = DecisionEngine(POLICY, TH)
NORM = {"collapse_repeats_max_run": 1, "join_separators": ["."], "leet_map": {}}
NO_RULES = RuleSet.from_config({"normalization": NORM, "rules": [], "whitelist": []}, POLICY)
HATE_RULE = RuleSet.from_config(
    {"normalization": NORM, "rules": [{"id": "r1", "label": "HATE", "pattern": "xyz"}], "whitelist": []}, POLICY)


def run(p, texts, y, rules=NO_RULES, **kw):
    return evaluate_pipeline(ENGINE, rules, p, texts, y, thresholds_status="placeholder", **kw)


def test_counts_for_any_action_and_hard_action_without_rules():
    # OFFENSIVE: p<0,5 -> ALLOW; 0,5<=p<0,9 -> DEMOTE; p>=0,9 -> REVIEW
    p = [0.1, 0.4, 0.6, 0.7, 0.95, 0.99]
    y = [0, 1, 1, 0, 1, 0]
    r = run(p, ["t"] * 6, y)
    a, h = r["any_action"], r["hard_action"]
    # Bị gắn cờ (p>=0,5): 0,6(1) 0,7(0) 0,95(1) 0,99(0) -> TP=2 FP=2; không cờ: 0,1(0) 0,4(1) -> TN=1 FN=1
    assert (a["tp"], a["fp"], a["fn"], a["tn"]) == (2, 2, 1, 1)
    # Hard (p>=0,9): 0,95(1) 0,99(0) -> TP=1 FP=1; còn lại 0,1(0) 0,4(1) 0,6(1) 0,7(0) -> TN=2 FN=2
    assert (h["tp"], h["fp"], h["fn"], h["tn"]) == (1, 1, 2, 2)
    assert a["precision"] == pytest.approx(0.5) and a["recall"] == pytest.approx(2 / 3)
    assert a["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3)) and a["accuracy"] == pytest.approx(3 / 6)
    assert h["precision"] == 0.5 and h["recall"] == pytest.approx(1 / 3)
    assert r["actions"]["ALLOW"] == {"n": 2, "toxic_rate": 0.5}
    assert r["actions"]["DEMOTE"] == {"n": 2, "toxic_rate": 0.5}
    assert r["actions"]["REVIEW"] == {"n": 2, "toxic_rate": 0.5}
    assert r["actions"]["LABEL"] == {"n": 0, "toxic_rate": None}
    assert r["labels"] == {"CLEAN": 2, "OFFENSIVE": 4} and r["label_source_rule"] == 0


def test_toxic_rate_per_action_is_not_symmetric_by_accident():
    # REVIEW (p>=0,9): hai độc hại, một sạch -> 2/3; ALLOW (p<0,5): toàn sạch -> 0; DEMOTE: toàn độc hại -> 1
    r = run([0.95, 0.99, 0.97, 0.1, 0.2, 0.6, 0.7], ["t"] * 7, [1, 1, 0, 0, 0, 1, 1])
    assert r["actions"]["REVIEW"] == {"n": 3, "toxic_rate": pytest.approx(2 / 3)}
    assert r["actions"]["ALLOW"] == {"n": 2, "toxic_rate": 0.0}
    assert r["actions"]["DEMOTE"] == {"n": 2, "toxic_rate": 1.0}


def test_without_rules_any_action_equals_thresholding_the_probability_at_default_low():
    rng = np.random.default_rng(0)
    p = rng.random(500)
    y = rng.integers(0, 2, 500)
    r = run(p, ["t"] * 500, y)
    flagged = p >= TH["per_label"]["OFFENSIVE"]["low"]
    assert r["any_action"]["tp"] == int((flagged & (y == 1)).sum())
    assert r["any_action"]["fp"] == int((flagged & (y == 0)).sum())


def test_rule_hit_flags_text_even_when_probability_is_low():
    r = run([0.01, 0.01], ["có xyz đây", "bình thường"], [1, 0], rules=HATE_RULE)
    assert r["labels"] == {"HATE": 1, "CLEAN": 1} and r["label_source_rule"] == 1
    assert r["n_rules"] == 1
    low_action = POLICY["ladder"]["HATE"]["low"]
    assert (r["any_action"]["tp"] == 1) == (low_action != "ALLOW")


def test_new_account_flag_is_applied_and_reported():
    p = [0.86, 0.86]  # giữa high-mới (0,85) và high (0,90) của OFFENSIVE
    old = run(p, ["t", "t"], [1, 1], is_new_account=False)
    new = run(p, ["t", "t"], [1, 1], is_new_account=True)
    assert old["hard_action"]["tp"] == 0 and new["hard_action"]["tp"] == 2 and new["is_new_account"] is True


def test_metadata_hash_status_and_determinism():
    r = run([0.2, 0.8], ["a", "b"], [0, 1])
    assert r["thresholds_status"] == "placeholder" and r["config_hash"] == ENGINE.config_hash
    assert r == run([0.2, 0.8], ["a", "b"], [0, 1])


def test_undefined_metrics_are_none_not_zero():
    r = run([0.1, 0.2], ["a", "b"], [0, 0])  # không có văn bản nào bị gắn cờ, không có mẫu độc hại
    assert r["any_action"]["precision"] is None and r["any_action"]["recall"] is None
    assert r["any_action"]["f1"] is None and r["any_action"]["accuracy"] == 1.0


@pytest.mark.parametrize("p,texts,y,msg", [
    ([0.5], ["a", "b"], [1, 0], "cùng độ dài"),
    ([0.5, 0.5], ["a"], [1, 0], "cùng độ dài"),
    ([], [], [], "mẫu"),
])
def test_rejects_mismatched_or_empty_input(p, texts, y, msg):
    with pytest.raises(ValueError, match=msg):
        run(p, texts, y)


def test_invalid_probability_propagates_instead_of_being_clipped():
    with pytest.raises(ValueError, match="p_toxic"):
        run([0.5, 1.2], ["a", "b"], [1, 0])


def test_custom_thresholds_change_results_and_hash():
    th = copy.deepcopy(TH)
    th["per_label"]["OFFENSIVE"] = {"low": 0.2, "high": 0.4}
    eng = DecisionEngine(POLICY, th)
    p, y = [0.3, 0.45], [1, 1]
    r = evaluate_pipeline(eng, NO_RULES, p, ["a", "b"], y, thresholds_status="chosen_on_gold")
    assert r["any_action"]["tp"] == 2 and r["hard_action"]["tp"] == 1
    assert r["config_hash"] != ENGINE.config_hash and r["thresholds_status"] == "chosen_on_gold"
