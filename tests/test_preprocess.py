import unicodedata

import pandas as pd

from src.data.preprocess import clean_dataframe, dedup_key, normalize_text, strip_accents

CFG = {"preprocess": {"min_chars": 2, "max_chars": 2000}}


def test_nfc_normalization():
    decomposed = unicodedata.normalize("NFD", "tiếng Việt")
    assert normalize_text(decomposed) == unicodedata.normalize("NFC", "tiếng Việt")


def test_strip_url_mention_and_spaces():
    assert normalize_text("xem  https://a.com/x   @user này") == "xem này"


def test_collapse_repeats():
    assert normalize_text("ngooooo quá") == "ngoo quá"
    assert normalize_text("hello 1000000") == "hello 1000000"  # không đụng chữ số


def test_strip_accents_and_d():
    assert strip_accents("Đồ ngu") == "Do ngu"


def test_dedup_key_catches_accent_and_punct_variants():
    a = dedup_key("Đồ ngu mà cũng bày đặt!!!")
    b = dedup_key("do ngu ma cung bay dat")
    assert a == b


def test_clean_dataframe_dedup_and_conflict():
    df = pd.DataFrame({
        "text": ["Hôm nay đẹp trời", "hom nay dep troi", "Đồ ngu", "đồ ngu!!", "a", "Câu riêng biệt"],
        "label": [0, 0, 1, 0, 0, 0],
    })
    out, stats = clean_dataframe(df, CFG)
    # "Hôm nay đẹp trời" & biến thể -> giữ 1; "Đồ ngu" nhãn mâu thuẫn -> loại cả nhóm; "a" quá ngắn
    assert len(out) == 2
    assert stats["n_conflict_groups"] == 1
    assert stats["n_dropped_length"] == 1
    assert stats["n_dropped_duplicates"] == 1
