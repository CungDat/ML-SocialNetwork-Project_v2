"""Vá lỗ hổng né rule đã đo ở slice 2.4: chữ rộng đầy đủ, chữ giống hệt (Kirin/Hy Lạp), chèn ký tự giữa chữ.

Từ giả vô hại. accent_strip vẫn là lựa chọn chủ ý (chỉ rule accent_insensitive bắt được).
"""
import pytest

from src.common.config import load_config
from src.moderation.policy import load_policy
from src.moderation.rules import RuleSet

SHIPPED = load_config("rules")["normalization"]


def ruleset(pattern="xoai", norm=SHIPPED):
    return RuleSet.from_config(
        {"normalization": norm, "rules": [{"id": "r", "label": "HATE", "pattern": pattern}], "whitelist": []},
        load_policy())


@pytest.mark.parametrize("text", [
    "ｘｏａｉ", "ＸＯＡＩ nhé",          # fullwidth
    "хоаі", "xοаi",                      # Kirin/Hy Lạp
    "x!oai", "xo#ai", "x~o%ai",          # chèn ký tự
])
def test_known_evasions_are_now_caught(text):
    assert ruleset().match(text), text


@pytest.mark.parametrize("text", ["xo ai", "đi!về", "toxoai", "x ! y", "ngày 5!"])
def test_innocent_text_still_does_not_match(text):
    assert not ruleset().match(text), text


def test_punctuation_between_words_keeps_the_word_boundary_in_the_plain_view():
    assert ruleset("xoai").match("ăn!xoai") and ruleset("xoai").match("xoai!ngon")


def test_real_foreign_script_words_are_not_turned_into_matches():
    assert not ruleset("xoai").match("привет мир")


def test_options_default_to_off_and_are_validated():
    assert not ruleset(norm={}).match("ｘｏａｉ")
    for bad in ({"unicode_nfkc": "yes"}, {"confusables": {"ab": "a"}}, {"inner_punct": ["!!"]},
                {"inner_punct": ["a"]}):
        with pytest.raises(ValueError):
            ruleset(norm=bad)


def test_shipped_adversarial_config_lists_only_accent_stripping_as_a_gap():
    assert load_config("adversarial")["known_gaps"] == ["accent_strip"]
