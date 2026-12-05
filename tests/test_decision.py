"""Bảng quyết định (Slice 2.3). Dùng policy/thresholds thật của repo và các bảng tiêm riêng.

Từ giả vô hại cho rule; không có từ thô tục trong test.
"""
import copy
import json

import numpy as np
import pytest

from src.moderation.decision import Decision, DecisionEngine
from src.moderation.policy import load_policy, load_thresholds
from src.moderation.rules import RuleHit, RuleSet
from tests.fixed_thresholds import FIXED

POLICY = load_policy()
TH = copy.deepcopy(FIXED)
ENGINE = DecisionEngine(POLICY, TH)
RANK = {a: i for i, a in enumerate(POLICY["actions"])}
NEUTRAL = POLICY["neutral_label"]
TOXIC_LABELS = [lab for lab in POLICY["labels"] if lab != NEUTRAL]
DELTA = TH["tightened_for_new_accounts"]["delta_high"]


def test_the_shipped_threshold_file_drives_a_monotonic_engine():
    engine = DecisionEngine(POLICY, load_thresholds(POLICY))
    for hits in ([], [RuleHit("r", "HATE", "x", (0, 1), "plain")]):
        for new in (False, True):
            ranks = [POLICY["actions"].index(engine.decide(p / 100, hits, new).action) for p in range(101)]
            assert ranks == sorted(ranks)


def hit(label="HATE", rule_id="r1", text="xyz"):
    return RuleHit(rule_id, label, text, (0, len(text)), "plain")


def band(label, new=False):
    t = TH["per_label"].get(label, TH["default"])
    return t["low"], t["high"] + (DELTA if new else 0.0)


def sample_p(label, zone, new):
    low, high = band(label, new)
    return {"low": low / 2, "mid": (low + high) / 2, "high": (high + 1) / 2}[zone]


# -------------------------- bảng đầy đủ: nhãn x vùng x tài khoản ----------------
def _table_cases():
    """(label, zone, new, có rule hit). Nhãn mặc định không cần rule nhưng vẫn kiểm cả hai đường;
    ở vùng low không có hit thì nhãn là CLEAN nên chỉ kiểm khi có hit."""
    cases = []
    for label in TOXIC_LABELS:
        for zone in ZONE_NAMES:
            for new in (False, True):
                cases.append((label, zone, new, True))
                if label == ENGINE.default_toxic and zone != "low":
                    cases.append((label, zone, new, False))
    return cases


ZONE_NAMES = ("low", "mid", "high")


@pytest.mark.parametrize("label,zone,new,with_hit", _table_cases())
def test_full_decision_table_matches_ladder(label, zone, new, with_hit):
    p = sample_p(label, zone, new)
    d = ENGINE.decide(p, [hit(label)] if with_hit else [], is_new_account=new)
    assert (d.label, d.zone) == (label, zone)
    assert d.action == POLICY["ladder"][label][zone]
    assert d.action in POLICY["actions"]
    assert d.trace["label_source"] == ("rule" if with_hit else "model")


@pytest.mark.parametrize("new", [False, True])
def test_clean_is_never_intervened_across_the_whole_clean_region(new):
    low, _ = band(ENGINE.default_toxic, new)
    for p in np.linspace(0, low - 1e-9, 200):
        d = ENGINE.decide(float(p), [], is_new_account=new)
        assert (d.label, d.action) == (NEUTRAL, "ALLOW")


# ----------------------------------- biên ngưỡng --------------------------------
@pytest.mark.parametrize("label", TOXIC_LABELS)
def test_threshold_boundaries_are_low_inclusive_and_high_inclusive(label):
    low, high = band(label)
    hits = [hit(label)]
    eps = 1e-9
    assert ENGINE.decide(low - eps, hits).zone == "low"
    assert ENGINE.decide(low, hits).zone == "mid"
    assert ENGINE.decide(high - eps, hits).zone == "mid"
    assert ENGINE.decide(high, hits).zone == "high"
    assert ENGINE.decide(0.0, hits).zone == "low" and ENGINE.decide(1.0, hits).zone == "high"


@pytest.mark.parametrize("label", TOXIC_LABELS)
def test_new_accounts_hit_the_high_zone_earlier_but_only_the_high_zone(label):
    low, high = band(label)
    _, high_new = band(label, True)
    assert high_new < high
    p = (high_new + high) / 2  # giữa hai ngưỡng high
    hits = [hit(label)]
    assert ENGINE.decide(p, hits, is_new_account=False).zone == "mid"
    assert ENGINE.decide(p, hits, is_new_account=True).zone == "high"
    assert ENGINE.decide(low - 1e-9, hits, is_new_account=True).zone == "low"  # ngưỡng low không đổi
    d = ENGINE.decide(p, hits, is_new_account=True)
    assert d.thresholds_used == {"low": low, "high": high_new, "new_account_adjusted": True}


# ------------------------------ nhãn: rule vs mô hình ---------------------------
def test_rule_hate_hit_with_zero_probability_is_still_hate_in_low_zone():
    d = ENGINE.decide(0.0, [hit("HATE")])
    assert (d.label, d.zone, d.action) == ("HATE", "low", POLICY["ladder"]["HATE"]["low"])
    assert d.action != "ALLOW" or POLICY["ladder"]["HATE"]["low"] == "ALLOW"
    assert d.trace["label_source"] == "rule"


def test_model_only_toxic_gets_default_label_never_hate():
    for p in np.linspace(0, 1, 101):
        assert ENGINE.decide(float(p), []).label in (NEUTRAL, ENGINE.default_toxic)


def test_default_label_threshold_not_the_hate_threshold_gates_model_only_content():
    # HATE.low=0,40 < OFFENSIVE.low=0,50: p=0,45 không có rule thì vẫn CLEAN (không mượn ngưỡng HATE)
    assert band("HATE")[0] < 0.45 < band("OFFENSIVE")[0]
    assert ENGINE.decide(0.45, []).label == NEUTRAL
    assert ENGINE.decide(band("OFFENSIVE")[0], []).label == "OFFENSIVE"


def test_heaviest_label_wins_among_multiple_hits():
    d = ENGINE.decide(0.7, [hit("OFFENSIVE", "a"), hit("HATE", "b"), hit("OFFENSIVE", "c")])
    assert d.label == "HATE" and d.trace["rule_ids"] == ["a", "b", "c"]


def test_offensive_rule_hit_with_low_probability_is_allowed_by_ladder():
    d = ENGINE.decide(0.01, [hit("OFFENSIVE")])
    assert (d.label, d.zone) == ("OFFENSIVE", "low")
    assert d.action == POLICY["ladder"]["OFFENSIVE"]["low"]


def test_neutral_or_unknown_rule_label_is_rejected():
    for bad in (hit(NEUTRAL), hit("KHONG_CO")):
        with pytest.raises(ValueError, match="nhãn"):
            ENGINE.decide(0.5, [bad])


# --------------------------------- bất biến -------------------------------------
@pytest.mark.parametrize("new", [False, True])
@pytest.mark.parametrize("hits_labels", [[], ["OFFENSIVE"], ["HATE"], ["OFFENSIVE", "HATE"]])
def test_action_never_decreases_as_probability_increases(hits_labels, new):
    hits = [hit(lab, f"r{i}") for i, lab in enumerate(hits_labels)]
    prev = -1
    for p in np.linspace(0, 1, 1001):
        r = RANK[ENGINE.decide(float(p), hits, is_new_account=new).action]
        assert r >= prev, (p, hits_labels)
        prev = r


@pytest.mark.parametrize("p", [0.0, 0.3, 0.5, 0.7, 0.95, 1.0])
def test_new_account_is_never_more_lenient(p):
    for hits in ([], [hit("OFFENSIVE")], [hit("HATE")]):
        old = RANK[ENGINE.decide(p, hits, is_new_account=False).action]
        new = RANK[ENGINE.decide(p, hits, is_new_account=True).action]
        assert new >= old


def test_adding_a_rule_hit_never_lowers_the_action():
    for new in (False, True):
        for p in np.linspace(0, 1, 201):
            base = RANK[ENGINE.decide(float(p), [], is_new_account=new).action]
            for lab in TOXIC_LABELS:
                with_hit = RANK[ENGINE.decide(float(p), [hit(lab)], is_new_account=new).action]
                assert with_hit >= base, (float(p), lab, new)


def test_every_decision_uses_a_policy_action_and_label():
    for p in np.linspace(0, 1, 51):
        for hits in ([], [hit("OFFENSIVE")], [hit("HATE")]):
            for new in (False, True):
                d = ENGINE.decide(float(p), hits, is_new_account=new)
                assert d.action in POLICY["actions"] and d.label in POLICY["labels"] and d.zone in ("low", "mid", "high")


# --------------------------------- đầu vào xấu ----------------------------------
@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -0.01, 1.01, "0.5", True, [0.5]])
def test_invalid_probability_is_rejected_not_guessed(bad):
    with pytest.raises(ValueError, match="p_toxic"):
        ENGINE.decide(bad, [])


@pytest.mark.parametrize("ok", [0, 1, 0.5, np.float32(0.5), np.float64(0.25), np.int64(1)])
def test_numeric_probability_types_are_accepted(ok):
    assert 0.0 <= ENGINE.decide(ok, []).p_toxic <= 1.0


# ------------------------------ kiểm tra cấu hình --------------------------------
def test_engine_rejects_invalid_policy_and_thresholds():
    bad_policy = copy.deepcopy(POLICY)
    bad_policy["ladder"]["CLEAN"]["high"] = "REMOVE"
    with pytest.raises(ValueError):
        DecisionEngine(bad_policy, TH)
    bad = copy.deepcopy(TH)
    bad["default"] = {"low": 0.9, "high": 0.5}
    with pytest.raises(ValueError):
        DecisionEngine(POLICY, bad)


@pytest.mark.parametrize("mutate", [
    lambda t: t["tightened_for_new_accounts"].update(delta_high=-0.5),  # default.high 0,90-0,5 = 0,40 <= low
    lambda t: t["tightened_for_new_accounts"].update(delta_high=+0.05),  # tài khoản mới không được nới
    lambda t: t["per_label"]["HATE"].update(low=0.93),                  # 0,95-0,05 = 0,90 <= 0,93
])
def test_new_account_adjustment_cannot_invert_or_loosen_thresholds(mutate):
    t = copy.deepcopy(TH)
    mutate(t)
    with pytest.raises(ValueError):
        DecisionEngine(POLICY, t)


def test_changing_inputs_after_construction_does_not_change_decisions():
    p, t = copy.deepcopy(POLICY), copy.deepcopy(TH)
    eng = DecisionEngine(p, t)
    before = eng.decide(0.7, [hit("HATE")]).action
    t["per_label"]["HATE"]["low"] = 0.99
    p["ladder"]["HATE"]["mid"] = "ALLOW"
    assert eng.decide(0.7, [hit("HATE")]).action == before


def test_custom_tables_drive_the_decision():
    t = copy.deepcopy(TH)
    t["per_label"]["OFFENSIVE"] = {"low": 0.2, "high": 0.4}
    eng = DecisionEngine(POLICY, t)
    assert eng.decide(0.3, []).label == "OFFENSIVE" and eng.decide(0.3, []).zone == "mid"
    assert ENGINE.decide(0.3, []).label == NEUTRAL


# ----------------------------------- trace ---------------------------------------
def test_trace_is_complete_deterministic_and_json_serializable():
    a = ENGINE.decide(0.93, [hit("HATE", "r9")], is_new_account=True, model_version="tfidf-1")
    b = ENGINE.decide(0.93, [hit("HATE", "r9")], is_new_account=True, model_version="tfidf-1")
    assert a == b and a.to_dict() == b.to_dict()
    d = a.to_dict()
    json.dumps(d)
    assert {"label_source", "model_version", "config_hash", "rule_ids", "is_new_account", "ladder_cell"} <= set(d["trace"])
    assert d["trace"]["model_version"] == "tfidf-1" and d["trace"]["ladder_cell"] == f"{a.label}.{a.zone}"
    assert len(d["trace"]["config_hash"]) == 64
    assert d["rule_hits"][0]["rule_id"] == "r9"


def test_trace_reproduces_the_decision_from_its_own_fields():
    d = ENGINE.decide(0.6, [hit("OFFENSIVE")])
    label, zone = d.trace["ladder_cell"].split(".")
    assert POLICY["ladder"][label][zone] == d.action
    t = d.thresholds_used
    assert (zone == "low") == (d.p_toxic < t["low"]) and (zone == "high") == (d.p_toxic >= t["high"])


def test_config_hash_changes_when_thresholds_or_policy_change():
    t = copy.deepcopy(TH)
    t["default"]["low"] = 0.51
    p = copy.deepcopy(POLICY)
    p["ladder"]["HATE"]["low"] = "LABEL"
    h0 = ENGINE.config_hash
    assert DecisionEngine(POLICY, t).config_hash != h0 and DecisionEngine(p, TH).config_hash != h0
    assert DecisionEngine(copy.deepcopy(POLICY), copy.deepcopy(TH)).config_hash == h0


def test_decision_is_immutable():
    d = ENGINE.decide(0.5, [])
    with pytest.raises(Exception):
        d.action = "REMOVE"
    assert isinstance(d, Decision)


# --------------------------- tích hợp với tầng rule --------------------------------
NORM = {"collapse_repeats_max_run": 1, "join_separators": [".", "-", "_"], "leet_map": {"0": "o"}}
RULES = RuleSet.from_config(
    {"normalization": NORM,
     "rules": [{"id": "r_hate", "label": "HATE", "pattern": "xyz"}],
     "whitelist": [{"id": "wl", "pattern": "xyz abc", "reason": "tên riêng"}]},
    POLICY,
)


def test_decide_text_applies_rules_evasion_and_whitelist():
    assert ENGINE.decide_text("nói xyz đi", 0.1, RULES).label == "HATE"
    assert ENGINE.decide_text("nói x.y.z đi", 0.1, RULES).label == "HATE"  # né bằng dấu chấm vẫn bị bắt
    d = ENGINE.decide_text("gặp xyz abc", 0.1, RULES)  # whitelist chặn rule; p thấp -> CLEAN
    assert (d.label, d.action) == (NEUTRAL, "ALLOW") and d.rule_hits == ()
    assert ENGINE.decide_text("bình thường", 0.1, RULES).label == NEUTRAL


def test_from_config_builds_engine_from_repo_files():
    eng = DecisionEngine.from_config()
    assert eng.config_hash == DecisionEngine(load_policy(), load_thresholds(load_policy())).config_hash
    assert eng.thresholds["status"] == load_thresholds(load_policy())["status"]
