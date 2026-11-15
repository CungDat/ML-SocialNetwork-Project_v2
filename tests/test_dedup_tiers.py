"""Hai tầng khóa (REVIEW F-07): khóa chính xác giữ dấu, khóa rộng chỉ để đo gần-trùng."""
import pandas as pd

from src.data.preprocess import clean_dataframe, dedup_key, loose_key
from src.data.split import loose_key_overlap

CFG = {"preprocess": {"min_chars": 2, "max_chars": 2000}}


def test_distinct_vietnamese_words_keep_distinct_exact_keys():
    keys = {dedup_key(w) for w in ["ma", "má", "mà", "mả", "mã", "mạ"]}
    assert len(keys) == 6


def test_loose_key_still_merges_unaccented_typing():
    assert len({loose_key(w) for w in ["ma", "má", "mà", "mả", "mã", "mạ"]}) == 1


def test_accent_only_difference_is_not_a_label_conflict():
    df = pd.DataFrame({"text": ["ói", "ối", "câu khác một", "câu khác hai"], "label": [1, 0, 0, 0]})
    out, stats = clean_dataframe(df, CFG)
    assert len(out) == 4 and stats["n_conflict_groups"] == 0


def test_punctuation_only_difference_is_still_a_conflict():
    df = pd.DataFrame({"text": [": D", "Đ**", ":D", "câu riêng biệt"], "label": [0, 1, 1, 0]})
    out, stats = clean_dataframe(df, CFG)
    # ": D" (0) và ":D" (1) cùng khóa chính xác -> mâu thuẫn thật; "Đ**" khác khóa chữ cái ("đ")
    assert stats["n_conflict_groups"] == 1


def test_clean_dataframe_exposes_loose_key_but_does_not_dedupe_on_it():
    df = pd.DataFrame({"text": ["hôm nay đẹp trời", "hom nay dep troi"], "label": [0, 0]})
    out, _ = clean_dataframe(df, CFG)
    assert len(out) == 2
    assert out["_loose_key"].nunique() == 1


def test_loose_key_overlap_reports_unaccented_near_duplicates():
    a = pd.DataFrame({"_key": ["hôm"], "_loose_key": ["hom"]})
    b = pd.DataFrame({"_key": ["hom"], "_loose_key": ["hom"]})
    c = pd.DataFrame({"_key": ["xyz"], "_loose_key": ["xyz"]})
    assert loose_key_overlap({"train": a, "val": b, "test": c}) == {
        "train&val": 1, "train&test": 0, "val&test": 0,
    }
    assert loose_key_overlap({"train": pd.DataFrame({"_key": ["a"]})}) == {}
