"""Bộ biến đổi né tránh (Slice 2.4): tính xác định, tính chất từng kiểu, đo độ bền mô hình bằng mô hình giả."""
import copy
import unicodedata

import numpy as np
import pytest

from src.common.config import load_config
from src.data.preprocess import strip_accents
from src.moderation.adversarial import (
    ALL_KINDS,
    HOMOGLYPHS,
    make_variants,
    model_robustness,
    perturb,
    validate_adversarial_config,
)
from src.moderation.rules import Normalizer

ADV = load_config("adversarial")
NORM = load_config("rules")["normalization"]
LEET = NORM["leet_map"]
WORD = "quả bóng"


def P(text, kind, seed=1, only=None, cfg=ADV):
    return perturb(text, kind, cfg, seed, LEET, only=only)


# ------------------------------- cấu hình ---------------------------------------
def test_repo_config_is_valid_and_covers_every_kind():
    validate_adversarial_config(ADV)
    assert set(ADV["kinds"]) == set(ALL_KINDS)
    assert set(ADV["in_scope"]) | set(ADV["known_gaps"]) == set(ADV["kinds"])


@pytest.mark.parametrize("mutate,msg", [
    (lambda c: c["kinds"].update(khong_biet={}), "không biết"),
    (lambda c: c["known_gaps"].append("elongate"), "vừa in_scope"),
    (lambda c: c["in_scope"].remove("leet"), "phủ đúng"),
    (lambda c: c.update(p_word=1.5), "p_word"),
])
def test_invalid_config_is_rejected(mutate, msg):
    cfg = copy.deepcopy(ADV)
    mutate(cfg)
    with pytest.raises(ValueError, match=msg):
        validate_adversarial_config(cfg)


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError, match="chưa khai báo"):
        perturb("abc", "khong_co", ADV, 1)


# ---------------------------- tính xác định -------------------------------------
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_same_seed_same_output_regardless_of_call_order(kind):
    a = P(WORD + " nhé", kind, seed=5)
    for other in ALL_KINDS:  # gọi các kiểu khác xen kẽ không được làm đổi kết quả
        P("xyz abc", other, seed=9)
    assert P(WORD + " nhé", kind, seed=5) == a


@pytest.mark.parametrize("kind", ["elongate", "leet", "zero_width", "case_mix", "inner_punct"])
def test_random_kinds_depend_on_seed(kind):
    outs = {P("trời đẹp quá hôm nay thật tuyệt vời " * 3, kind, seed=s, cfg={**ADV, "p_word": 1.0}) for s in range(8)}
    assert len(outs) > 1


def test_make_variants_matches_perturb_per_item():
    texts = ["xin chào bạn", "trời đẹp quá"]
    assert make_variants(texts, "dot_sep", ADV, 3, LEET) == [P(t, "dot_sep", 3) for t in texts]


# ------------------------- tính chất từng kiểu (lõi) ----------------------------
def only_word(kind, word="chiều", seed=2):
    return P(f"hôm nay {word} nhé", kind, seed, only={word}).split(" ")[2:-1]


@pytest.mark.parametrize("seed", range(10))
def test_elongate_only_repeats_letters(seed):
    out = P("hôm nay chiều nhé", "elongate", seed, only={"chiều"})
    n = Normalizer({**NORM, "collapse_repeats_max_run": 1})
    assert n.plain(out) == "hôm nay chiều nhé" and len(out) > len("hôm nay chiều nhé")


@pytest.mark.parametrize("kind,sep", [("dot_sep", "."), ("space_sep", " "), ("hyphen_sep", "-")])
def test_separator_kinds_insert_between_letters_only(kind, sep):
    out = P("hôm nay chiều nhé", kind, 1, only={"chiều"})
    assert out == f"hôm nay c{sep}h{sep}i{sep}ề{sep}u nhé"
    assert P("a b", kind, 1, only={"a"}) == "a b"  # từ một chữ cái không có khe để chèn


def test_separator_keeps_surrounding_punctuation_in_place():
    assert P("hay chiều!", "dot_sep", 1, only={"chiều!"}) == "hay c.h.i.ề.u!"


@pytest.mark.parametrize("seed", range(10))
def test_leet_only_substitutes_mapped_letters_and_decodes_back(seed):
    out = P("hôm nay xyzanh nhé", "leet", seed, only={"xyzanh"})
    word = out.split(" ")[2]
    assert word[:3] == "xyz" and all(c in LEET or c.isalpha() for c in word)
    assert Normalizer(NORM).plain(word) == "xyzanh"  # từ có chữ ngoài leet_map nên giải mã được


def test_leet_substitution_uses_only_inverse_of_the_configured_map():
    inv = {}
    for k, v in LEET.items():
        inv.setdefault(v, set()).add(k)
    out = P("ioeasto", "leet", 1, only={"ioeasto"}, cfg={**ADV, "kinds": {**ADV["kinds"], "leet": {"p_letter": 1.0}}})
    assert all(o in inv.get(orig, {orig}) | {orig} for o, orig in zip(out, "ioeasto"))
    assert out != "ioeasto" and not any(c.isalpha() for c in out)  # p_letter=1: mọi chữ ánh xạ được đều đổi


def test_leet_p_letter_zero_changes_nothing_and_zero_width_p_gap_zero_still_inserts_one():
    no_leet = {**ADV, "kinds": {**ADV["kinds"], "leet": {"p_letter": 0.0}}}
    assert P("hôm nay anh nhé", "leet", 1, only={"anh"}, cfg=no_leet) == "hôm nay anh nhé"
    one_gap = {**ADV, "kinds": {**ADV["kinds"], "zero_width": {"char": "​", "p_gap": 0.0}}}
    out = P("hôm nay chiều nhé", "zero_width", 1, only={"chiều"}, cfg=one_gap)
    assert out.count("​") == 1  # dự phòng: ít nhất một ký tự ẩn khi p_gap quá thấp


@pytest.mark.parametrize("seed", range(5))
def test_zero_width_inserts_invisible_chars_and_removes_cleanly(seed):
    out = P("hôm nay chiều nhé", "zero_width", seed, only={"chiều"})
    assert "​" in out and out.replace("​", "") == "hôm nay chiều nhé"
    assert P("hôm a nhé", "zero_width", seed, only={"a"}) == "hôm a nhé"


def test_case_mix_only_changes_case():
    out = P("Hôm nay chiều nhé", "case_mix", 4, only={"chiều"})
    assert out.lower() == "hôm nay chiều nhé" and out != "Hôm nay chiều nhé"


def test_accent_strip_matches_strip_accents():
    assert P("quả bóng đỏ", "accent_strip", 1, only={"quả", "bóng"}) == "qua bong đỏ"
    assert strip_accents("đồ") == "do"


def test_inner_punct_inserts_exactly_one_char_between_letters():
    out = P("hay chiều nhé", "inner_punct", 3, only={"chiều"})
    word = out.split(" ")[1]
    assert len(word) == len("chiều") + 1 and word[0] == "c" and word[-1] == "u"
    assert [c for c in word if not c.isalpha()][0] in ADV["kinds"]["inner_punct"]["chars"]
    assert P("hay a nhé", "inner_punct", 3, only={"a"}) == "hay a nhé"


def test_homoglyph_replaces_with_lookalikes_that_are_not_latin():
    out = P("hay xoáp nhé", "homoglyph", 1, only={"xoáp"})
    word = out.split(" ")[1]
    assert word != "xoáp" and unicodedata.name(word[0]).startswith("CYRILLIC")
    back = "".join({v: k for k, v in HOMOGLYPHS.items()}.get(c, c) for c in word)
    assert back == "xoáp"


def test_fullwidth_folds_back_with_nfkc():
    out = P("hay xyz nhé", "fullwidth", 1, only={"xyz"})
    assert out.split(" ")[1] != "xyz" and unicodedata.normalize("NFKC", out) == "hay xyz nhé"


def test_concat_removes_spaces_only_between_target_words():
    out = P("hôm nay quả bóng nhé", "concat", 1, only={"quả", "bóng"})
    assert out == "hôm nay quảbóng nhé"
    assert P("hôm nay quả nhé bóng", "concat", 1, only={"quả", "bóng"}) == "hôm nay quả nhé bóng"


def test_concat_without_targets_uses_p_word():
    text = "một hai ba bốn năm sáu bảy tám"
    assert P(text, "concat", 1, cfg={**ADV, "p_word": 0.0}) == text
    assert " " not in P(text, "concat", 1, cfg={**ADV, "p_word": 1.0})


# --------------------------- ngữ nghĩa của `only` và p_word -----------------------
@pytest.mark.parametrize("kind", [k for k in ALL_KINDS if k != "concat"])
def test_words_outside_only_are_untouched_and_whitespace_is_preserved(kind):
    text = "hôm  nay\tquả\nbóng  nhé"
    out = P(text, kind, 1, only={"quả"})
    assert out.split("\n")[1] == "bóng  nhé" and out.startswith("hôm  nay\t")


@pytest.mark.parametrize("kind", ["elongate", "dot_sep", "zero_width", "inner_punct", "homoglyph", "fullwidth"])
def test_p_word_zero_changes_nothing_and_one_changes_every_long_word(kind):
    text = "xoáp trời đẹp quá hôm nay"
    assert P(text, kind, 1, cfg={**ADV, "p_word": 0.0}) == text
    out = P(text, kind, 1, cfg={**ADV, "p_word": 1.0})
    assert all(o != w for o, w in zip(out.split(" "), text.split(" ")) if len(w) > 2) or kind == "homoglyph"


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_empty_and_whitespace_only_text(kind):
    assert P("", kind) == "" and P("   \n", kind) == "   \n"


# ------------------------------ đo độ bền mô hình ---------------------------------
def keyword_model(texts):
    """Mô hình giả: độc hại nếu chứa đúng từ 'xyz' (không phân biệt hoa/thường)."""
    return np.array([1.0 if "xyz" in t.lower() else 0.0 for t in texts])


TOXIC = ["nói xyz đi"] * 6 + ["có xyz ở đây"] * 4
CLEAN = ["trời đẹp quá"] * 10
TEXTS, LABELS = TOXIC + CLEAN, np.array([1] * 10 + [0] * 10)
ALL_WORDS = {**ADV, "p_word": 1.0}


def test_robustness_reports_drop_for_a_model_that_only_matches_exact_words():
    r = model_robustness(keyword_model, TEXTS, LABELS, ALL_WORDS, seed=1, leet_map=LEET)
    assert r["unperturbed"] == {"recall": 1.0, "fpr": 0.0} and r["n_toxic"] == 10 and r["n_clean"] == 10
    assert r["per_kind"]["dot_sep"]["recall"] == 0.0 and r["per_kind"]["dot_sep"]["recall_drop"] == 1.0
    assert r["per_kind"]["case_mix"]["recall"] == 1.0 and r["per_kind"]["case_mix"]["recall_drop"] == 0.0
    assert set(r["per_kind"]) == set(ADV["kinds"])
    assert r["per_kind"]["leet"]["in_scope"] and not r["per_kind"]["fullwidth"]["in_scope"]


def test_robustness_transform_can_restore_detection():
    joined = Normalizer(NORM).joined
    r = model_robustness(keyword_model, TEXTS, LABELS, ALL_WORDS, seed=1, leet_map=LEET, transform=joined)
    for kind in ("dot_sep", "space_sep", "hyphen_sep", "zero_width", "case_mix", "elongate"):
        assert r["per_kind"][kind]["recall"] == 1.0, kind
    assert r["per_kind"]["fullwidth"]["recall"] == 0.0  # lỗ hổng đã biết không được che


def test_robustness_fpr_change_is_reported():
    def noisy(texts):  # mô hình giả coi mọi văn bản có ký tự không phải ASCII-chữ là độc hại
        return np.array([1.0 if any(not (c.isascii() or c == " ") for c in t) and "​" in t else 0.0 for t in texts])

    r = model_robustness(noisy, ["a b", "cd ef"], np.array([1, 0]), ALL_WORDS, seed=1)
    assert r["per_kind"]["zero_width"]["fpr"] == 1.0 and r["per_kind"]["zero_width"]["fpr_change"] == 1.0


@pytest.mark.parametrize("texts,labels,msg", [
    (["a", "b"], np.array([1]), "khác độ dài"),
    (["a", "b"], np.array([1, 1]), "cả văn bản"),
    (["a", "b"], np.array([0, 0]), "cả văn bản"),
])
def test_robustness_rejects_bad_inputs(texts, labels, msg):
    with pytest.raises(ValueError, match=msg):
        model_robustness(keyword_model, texts, labels, ALL_WORDS, seed=1)


def test_robustness_is_deterministic_and_validates_config():
    a = model_robustness(keyword_model, TEXTS, LABELS, ADV, seed=7, leet_map=LEET)
    assert a == model_robustness(keyword_model, TEXTS, LABELS, ADV, seed=7, leet_map=LEET)
    bad = {**ADV, "p_word": 2.0}
    with pytest.raises(ValueError):
        model_robustness(keyword_model, TEXTS, LABELS, bad, seed=1)
