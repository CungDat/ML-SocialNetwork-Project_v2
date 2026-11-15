"""Tầng rule (Slice 2.1). Chỉ dùng từ giả vô hại: không có từ thô tục trong test hay config."""
import copy

import pytest

from src.common.config import ROOT

from src.moderation.policy import load_policy
from src.moderation.rules import Normalizer, RuleSet, load_rules, top_label

NORM = {
    "collapse_repeats_max_run": 1,
    "join_separators": [".", "-", "_", "*", "+", ",", "/", "|"],
    "leet_map": {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"},
}
POLICY = load_policy()


def make(rules=(), whitelist=(), norm=NORM):
    return RuleSet.from_config({"normalization": norm, "rules": list(rules), "whitelist": list(whitelist)}, POLICY)


def R(id_, pattern, label="HATE", **kw):
    return {"id": id_, "label": label, "pattern": pattern, **kw}


def ids(hits):
    return sorted({h.rule_id for h in hits})


# ------------------------------ chuẩn hóa -------------------------------------
def test_plain_view_lowercases_collapses_repeats_and_strips_punctuation():
    n = Normalizer(NORM)
    assert n.plain("XYZABC!!!  Hello,   World") == "xyzabc helo world"  # "ll" -> "l" khi max_run=1
    assert n.plain("xyzzzzabc") == "xyzabc"


def test_zero_width_and_urls_are_removed_and_mentions_kept_by_default():
    n = Normalizer(NORM)
    assert n.plain("xyz​abc") == "xyzabc"
    # Mention được giữ lại và "@" bị giải mã leet thành "a" ("@ten" -> "aten"): hệ quả có chủ đích của việc
    # không xóa mention. Phụ tác dụng tốt: "@xyz" thành "axyz", không khớp rule "xyz".
    assert n.plain("xem https://a.com/x @ten xyzabc") == "xem aten xyzabc"
    assert make([R("r1", "xyz")]).match("chào @xyz nhé") == []
    stripped = Normalizer({**NORM, "strip_mentions": True})
    assert stripped.plain("xem https://a.com/x @ten xyzabc") == "xem xyzabc"


def test_leet_at_sign_is_not_destroyed_by_mention_stripping():
    n = Normalizer(NORM)
    assert n.plain("n@y xyz@bc @nh") == "nay xyzabc anh"


def test_joined_view_merges_runs_of_single_letters_only():
    n = Normalizer(NORM)
    assert n.joined("x.y.z") == "xyz"
    assert n.joined("x y z!") == "xyz"
    assert n.joined("x-y-z abc") == "xyz abc"
    assert n.joined("một x hai") == "một x hai"  # một chữ cái đơn không bị nối
    assert n.plain("x.y.z") == "x y z"


def test_leet_only_applies_to_tokens_with_letters_and_mapped_chars():
    n = Normalizer(NORM)
    assert n.plain("xy0z") == "xyoz"
    assert n.plain("1000 20 abc") == "1000 20 abc"  # số thuần không đổi
    assert n.plain("m@") == "ma"


def test_missing_values_normalize_to_empty():
    n = Normalizer(NORM)
    assert n.plain(float("nan")) == "" and n.joined(None) == ""


# --------------------------------- khớp ---------------------------------------
def test_matches_whole_words_only():
    rs = make([R("r1", "xyz")])
    assert ids(rs.match("có xyz ở đây")) == ["r1"]
    assert rs.match("xyzabc và abcxyz") == []  # không khớp nửa từ


def test_matches_multiword_pattern_and_is_case_and_punct_insensitive():
    rs = make([R("r1", "cụm từ giả")])
    assert ids(rs.match("CỤM,  từ... GIẢ!")) == ["r1"]
    assert rs.match("cụm giả từ") == []


@pytest.mark.parametrize("variant", ["xyzzzz", "x.y.z", "x y z", "x-y-z", "x_y_z", "x*y*z", "xy​z", "x.y.z!!"])
def test_evasion_variants_still_match(variant):
    assert ids(make([R("r1", "xyz")]).match(f"nói {variant} đi")) == ["r1"]


def test_leet_variant_matches():
    assert ids(make([R("r1", "tosa")]).match("nói t0sa đi")) == ["r1"]
    assert ids(make([R("r1", "ease")]).match("nói 3a$3")) == ["r1"]


def test_accent_sensitive_by_default_and_insensitive_on_request():
    sens = make([R("r1", "xấu")])
    insens = make([R("r1", "xấu", accent_insensitive=True)])
    assert sens.match("rất xau") == []
    assert ids(sens.match("rất xấu")) == ["r1"]
    assert ids(insens.match("rất xau")) == ["r1"]
    assert insens.match("rất xâu") != []  # mọi biến thể dấu


def test_distinct_vietnamese_words_are_not_merged_by_default():
    rs = make([R("r1", "má")])
    assert ids(rs.match("má ơi")) == ["r1"]
    for other in ("ma", "mà", "mả", "mã", "mạ"):
        assert rs.match(f"{other} ơi") == [], other


def test_hit_reports_span_text_and_view():
    h = make([R("r1", "xyz")]).match("a xyz b")[0]
    assert (h.rule_id, h.label, h.matched_text, h.view) == ("r1", "HATE", "xyz", "plain")
    assert "a xyz b"[h.span[0]:h.span[1]] == "xyz"


def test_obfuscated_hit_comes_from_joined_view_and_is_not_duplicated():
    hits = make([R("r1", "xyz")]).match("x.y.z")
    assert [(h.view, h.matched_text) for h in hits] == [("joined", "xyz")]
    assert len(make([R("r1", "xyz")]).match("xyz")) == 1  # cùng hit ở hai góc nhìn chỉ tính một lần


@pytest.mark.parametrize("variant", [
    "q u ả b ó n g", "q.u.ả b.ó.n.g", "q-u-ả-b-ó-n-g", "quảbóng", "quả b ó n g", "q.u.ả bóng", "QUẢ.BÓNG"[:0] + "quảbóng!",
])
def test_multiword_pattern_survives_letter_splitting_and_concatenation(variant):
    rs = make([R("r1", "quả bóng")])
    assert ids(rs.match(f"hôm nay {variant} nhé")) == ["r1"], variant


def test_compact_match_needs_the_whole_token_and_does_not_apply_to_single_word_rules():
    rs = make([R("r1", "quả bóng")])
    assert rs.match("quảbóngx") == [] and rs.match("xquảbóng") == []  # không khớp một phần token
    assert rs.match("quả  bóng khác") != []  # khớp thường vẫn hoạt động
    assert make([R("r1", "xyz")]).match("x y z")[0].matched_text == "xyz"  # nhờ góc nhìn joined, không phải compact


def test_compact_match_respects_accent_insensitive_and_whitelist():
    assert make([R("r1", "quả bóng", accent_insensitive=True)]).match("quabong") != []
    # token viết liền CÓ dấu cũng phải khớp khi rule không nhạy dấu (phải bỏ dấu cả token, không chỉ pattern)
    assert make([R("r1", "quả bóng", accent_insensitive=True)]).match("xem QUẢBÓNG đi") != []
    assert make([R("r1", "quả bóng", accent_insensitive=True)]).match("q.u.ả b.ó.n.g") != []
    assert make([R("r1", "quả bóng")]).match("quabong") == []
    rs = make([R("r1", "quả bóng")], [{**WL, "pattern": "quảbóng đỏ"}])
    assert rs.match("có quảbóng đỏ ở đây") == []  # whitelist chồng lên hit compact
    assert ids(rs.match("có quảbóng xanh")) == ["r1"]


def test_repeated_occurrences_are_all_reported():
    assert len(make([R("r1", "xyz")]).match("xyz và xyz")) == 2


def test_multiple_rules_and_top_label_picks_heaviest():
    rs = make([R("r_off", "abc", label="OFFENSIVE"), R("r_hate", "xyz", label="HATE")])
    hits = rs.match("abc xyz")
    assert ids(hits) == ["r_hate", "r_off"]
    assert top_label(hits, POLICY["labels"]) == "HATE"
    assert top_label([h for h in hits if h.label == "OFFENSIVE"], POLICY["labels"]) == "OFFENSIVE"
    assert top_label([], POLICY["labels"]) is None


def test_empty_and_missing_text_give_no_hits():
    rs = make([R("r1", "xyz")])
    assert rs.match("") == [] and rs.match(None) == [] and rs.match(float("nan")) == []
    assert make().match("bất kỳ") == []


# -------------------------------- whitelist -----------------------------------
WL = {"id": "wl1", "pattern": "xyz abc", "reason": "tên riêng"}


def test_whitelist_suppresses_overlapping_hit():
    rs = make([R("r1", "xyz")], [WL])
    assert rs.match("gặp xyz abc hôm nay") == []
    assert ids(rs.match("gặp xyz hôm nay")) == ["r1"]


def test_whitelist_must_overlap_the_hit_not_just_appear_in_text():
    rs = make([R("r1", "xyz")], [{**WL, "pattern": "abc def"}])
    assert ids(rs.match("xyz và abc def")) == ["r1"]


def test_whitelist_before_or_next_to_the_hit_does_not_suppress_it():
    rs = make([R("r1", "xyz")], [{**WL, "pattern": "abc def"}])
    assert ids(rs.match("abc def xyz")) == ["r1"]  # whitelist hoàn toàn nằm trước chỗ khớp
    assert ids(rs.match("abc def và xyz")) == ["r1"]
    rs2 = make([R("r1", "xyz")], [{**WL, "pattern": "abc"}])
    assert ids(rs2.match("abc xyz")) == ["r1"]  # liền kề nhưng không chồng lên


def test_whitelist_overlapping_only_part_of_the_hit_still_suppresses():
    rs = make([R("r1", "xyz abc")], [{**WL, "pattern": "abc def"}])
    assert rs.match("xyz abc def") == []  # chồng một phần ("abc") là đủ


def test_whitelist_only_blocks_listed_rules():
    rs = make([R("r1", "xyz"), R("r2", "abc", label="OFFENSIVE")], [{**WL, "blocks": ["r1"]}])
    assert ids(rs.match("xyz abc")) == ["r2"]


def test_whitelist_applies_to_evasion_views_too():
    rs = make([R("r1", "xyz")], [WL])
    assert rs.match("xyz abc") == [] and rs.match("x.y.z abc") == []


# -------------------------------- kiểm tra cấu hình ---------------------------
@pytest.mark.parametrize("rules,whitelist,msg", [
    ([R("a", "x1"), R("a", "x2")], [], "trùng"),
    ([R("a", "xyz", label="CLEAN")], [], "label"),
    ([R("a", "xyz", label="KHONG_CO")], [], "label"),
    ([R("a", "!!! ...")], [], "rỗng"),
    ([{"id": "a", "label": "HATE"}], [], "thiếu"),
    ([R("a", "xyz"), R("b", "xyz")], [], "trùng pattern"),
    ([R("a", "xyz", accent_insensitive="yes")], [], "bool"),
    ([R("a", "a")], [], "quá ngắn"),
    ([R("a", "! a !")], [], "quá ngắn"),
    ([R("a", "xyz")], [{"id": "w", "pattern": "abc", "reason": "r", "blocks": ["khong_co"]}], "blocks"),
    ([R("a", "xyz")], [{"id": "w", "pattern": "abc"}], "thiếu"),
    ([R("a", "xyz")], [WL, WL], "trùng"),
])
def test_invalid_rule_config_is_rejected(rules, whitelist, msg):
    with pytest.raises(ValueError, match=msg):
        make(rules, whitelist)


@pytest.mark.parametrize("norm", [
    {"collapse_repeats_max_run": -1},
    {"join_separators": ["ab"]},
    {"leet_map": {"0": "oo"}},
    {"leet_map": {"00": "o"}},
])
def test_invalid_normalization_config_is_rejected(norm):
    with pytest.raises(ValueError):
        make(norm=norm)


def test_accent_only_duplicate_patterns_are_rejected_when_insensitive():
    with pytest.raises(ValueError, match="trùng pattern"):
        make([R("a", "xấu", accent_insensitive=True), R("b", "xàu", accent_insensitive=True)])


def test_repo_rules_yaml_is_a_conservative_hate_only_draft():
    rs = load_rules()
    assert rs.rules, "rules.yaml có bản nháp rule HATE (AI soạn, chưa được người duyệt)"
    assert {r.label for r in rs.rules} == {"HATE"}  # OFFENSIVE cố ý không có: không đổi hành động nào với policy hiện tại
    assert len({r.id for r in rs.rules}) == len(rs.rules) and all(r.note for r in rs.rules)
    assert rs.match("bất kỳ văn bản nào bình thường") == []
    assert [h.rule_id for h in rs.match("đừng gọi họ là khựa")] == ["hate_khua"]
    assert rs.match("mọi người đều vui") == [] and rs.match("quá khứ") == []  # không khớp nửa từ / từ thông dụng


def test_rules_yaml_header_declares_it_is_an_unreviewed_ai_draft():
    text = (ROOT / "configs" / "rules.yaml").read_text(encoding="utf-8")
    assert "CHƯA ĐƯỢC CON NGƯỜI DUYỆT" in text  # xóa dòng này chỉ khi bạn đã thật sự duyệt
    assert "rule_evidence_vihos.json" in text


def test_validation_does_not_mutate_inputs():
    cfg = {"normalization": copy.deepcopy(NORM), "rules": [R("a", "xyz")], "whitelist": []}
    before = copy.deepcopy(cfg)
    RuleSet.from_config(cfg, POLICY)
    assert cfg == before
