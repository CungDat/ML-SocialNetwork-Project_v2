"""Đo tầng rule (Slice 2.4). Từ điển giả vô hại; cấu hình rules/adversarial lấy từ repo."""
import numpy as np
import pytest

from src.common.config import load_config
from src.moderation.policy import load_policy
from src.moderation.rule_eval import evaluate_rules, evasion_recall
from src.moderation.rules import RuleSet

ADV = load_config("adversarial")
NORM = load_config("rules")["normalization"]
LEET = NORM["leet_map"]
POLICY = load_policy()
STAND_IN = ["quả bóng", "cái bàn", "xin chào", "bánh mì", "tuyệt vời", "xyzabc", "thầy giáo", "chiều nay",
            "anh em", "ba mươi"]


def make(words=STAND_IN, whitelist=(), acc=False, labels=None):
    rules = [{"id": f"r{i}", "label": (labels or {}).get(i, "HATE"), "pattern": w, "accent_insensitive": acc}
             for i, w in enumerate(words)]
    return RuleSet.from_config({"normalization": NORM, "rules": rules, "whitelist": list(whitelist)}, POLICY)


# ------------------------------ evaluate_rules -----------------------------------
def test_precision_recall_f1_on_known_counts():
    rs = RuleSet.from_config({"normalization": NORM, "whitelist": [], "rules": [
        {"id": "r1", "label": "HATE", "pattern": "xyz"}, {"id": "r2", "label": "OFFENSIVE", "pattern": "abc"}]}, POLICY)
    texts = ["xyz", "abc", "xyz abc", "sạch", "xyz sạch", "abc"]
    y = [1, 1, 1, 0, 0, 0]
    r = evaluate_rules(rs, texts, y)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (3, 2, 0, 1)
    assert r["precision"] == pytest.approx(0.6) and r["recall"] == 1.0 and r["f1"] == pytest.approx(0.75)
    assert r["texts_with_hit_by_label"] == {"HATE": 3, "OFFENSIVE": 3}
    assert r["by_rule"]["r1"] == {"hits": 3, "on_toxic": 2, "on_clean": 1}
    assert r["by_rule"]["r2"] == {"hits": 3, "on_toxic": 2, "on_clean": 1}
    assert r["evaluated"] and r["n"] == 6 and r["n_rules"] == 2


def test_missed_toxic_texts_lower_recall():
    rs = make(["xyzabc"])
    r = evaluate_rules(rs, ["xyzabc", "nội dung khác", "lại khác"], [1, 1, 0])
    assert (r["tp"], r["fn"], r["fp"], r["tn"]) == (1, 1, 0, 1)
    assert r["recall"] == 0.5 and r["precision"] == 1.0


def test_undefined_metrics_are_none_not_zero():
    r = evaluate_rules(make(["xyzabc"]), ["sạch", "sạch nữa"], [0, 0])
    assert r["precision"] is None and r["recall"] is None and r["f1"] is None


def test_empty_ruleset_is_not_evaluated_instead_of_reporting_zeros():
    rs = RuleSet.from_config({"normalization": NORM, "rules": [], "whitelist": []}, POLICY)
    for out in (evaluate_rules(rs, ["x"], [1]), evasion_recall(rs, ADV, 1, LEET)):
        assert out["evaluated"] is False and "rule" in out["reason"]
        assert "precision" not in out and "per_kind" not in out


def test_evaluate_rules_rejects_length_mismatch():
    with pytest.raises(ValueError, match="khác độ dài"):
        evaluate_rules(make(["xyzabc"]), ["a", "b"], [1])


def test_evaluate_rules_accepts_numpy_labels():
    r = evaluate_rules(make(["xyzabc"]), ["xyzabc", "sạch"], np.array([1, 0]))
    assert r["precision"] == 1.0 and r["recall"] == 1.0


# ------------------------------ evasion_recall -----------------------------------
@pytest.mark.parametrize("seed", range(1, 9))
def test_in_scope_evasions_are_all_caught_for_a_sane_lexicon(seed):
    res = evasion_recall(make(), ADV, seed, LEET)
    assert res["evaluated"] and res["n_rules_measured"] == len(STAND_IN) and res["rules_skipped_baseline_missed"] == []
    for kind in ADV["in_scope"]:
        k = res["per_kind"][kind]
        assert k["in_scope"] and k["recall"] == 1.0, (kind, seed, k["rules_with_misses"])
    assert all(v["fp_rate"] == 0.0 for v in res["clean_false_positives"].values())


def test_known_gaps_are_measured_as_gaps_and_not_hidden():
    res = evasion_recall(make(), ADV, 1, LEET)
    for kind in ADV["known_gaps"]:
        k = res["per_kind"][kind]
        assert not k["in_scope"] and k["recall"] < 1.0, kind
    assert res["per_kind"]["fullwidth"]["recall"] == 0.0 and res["per_kind"]["inner_punct"]["recall"] == 0.0


def test_accent_strip_is_caught_only_by_accent_insensitive_rules():
    assert evasion_recall(make(acc=True), ADV, 1, LEET)["per_kind"]["accent_strip"]["recall"] == 1.0
    assert evasion_recall(make(acc=False), ADV, 1, LEET)["per_kind"]["accent_strip"]["recall"] < 1.0


def test_leet_can_miss_words_made_only_of_mappable_letters():
    cfg = {**ADV, "kinds": {**ADV["kinds"], "leet": {"p_letter": 1.0}}}
    res = evasion_recall(make(["tosa", "xyzabc"]), cfg, 1, LEET)
    assert res["per_kind"]["leet"]["rules_with_misses"].keys() == {"r0"}  # "tosa" -> "7054" (toàn chữ số)
    assert res["per_kind"]["leet"]["recall"] == 0.5


def test_rules_missed_at_baseline_are_skipped_not_counted_as_misses():
    wl = [{"id": "wl", "pattern": "xyzabc", "reason": "tên riêng"}]
    res = evasion_recall(make(["xyzabc", "quả bóng"], whitelist=wl), ADV, 1, LEET)
    assert res["rules_skipped_baseline_missed"] == ["r0"] and res["n_rules_measured"] == 1
    assert all(k["recall"] == 1.0 for kind, k in res["per_kind"].items() if k["in_scope"])


def test_clean_false_positives_are_detected():
    # rule trùng cụm của câu sạch: mọi biến thể in_scope của câu sạch đều bị bắt -> fp_rate > 0
    res = evasion_recall(make(["trời đẹp"]), ADV, 1, LEET)
    assert res["clean_false_positives"]["case_mix"]["fp_rate"] > 0


def test_evasion_recall_is_deterministic_and_target_phrase_is_isolated_from_carrier():
    a = evasion_recall(make(), ADV, 3, LEET)
    assert a == evasion_recall(make(), ADV, 3, LEET)
    # "nay" vừa nằm trong câu dẫn "hôm nay..." vừa trong cụm đích "chiều nay": không được làm sai phép đo
    res = evasion_recall(make(["chiều nay"]), ADV, 3, LEET)
    assert all(res["per_kind"][k]["recall"] == 1.0 for k in ("dot_sep", "space_sep", "hyphen_sep"))


def test_evasion_recall_validates_adversarial_config():
    with pytest.raises(ValueError):
        evasion_recall(make(), {**ADV, "p_word": 3.0}, 1, LEET)


# ------------------------------ property (hypothesis) -----------------------------
def test_property_every_in_scope_variant_of_a_sane_rule_is_detected():
    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    from src.moderation.adversarial import perturb

    rs = make()
    pool = [(f"r{i}", w) for i, w in enumerate(STAND_IN)]

    @settings(max_examples=150, deadline=None)
    @given(st.sampled_from(pool), st.sampled_from(ADV["in_scope"]), st.integers(0, 10_000),
           st.sampled_from(ADV["carriers"]))
    def check(rule, kind, seed, carrier):
        rid, phrase = rule
        variant = carrier.format(w=perturb(phrase, kind, ADV, seed, LEET, only=set(phrase.split())))
        assert any(h.rule_id == rid for h in rs.match(variant)), (kind, seed, variant)

    check()
