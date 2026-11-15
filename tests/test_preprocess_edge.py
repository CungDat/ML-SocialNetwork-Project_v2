"""Trường hợp biên của preprocess (REVIEW F-06, F-08, F-09)."""
import time

import numpy as np
import pandas as pd

from src.data.load_vihos import to_binary_frame
from src.data.preprocess import clean_dataframe, dedup_key, normalize_text

CFG = {"preprocess": {"min_chars": 2, "max_chars": 2000}}


def test_missing_values_normalize_to_empty():
    assert normalize_text(float("nan")) == ""
    assert normalize_text(pd.NA) == ""
    assert normalize_text(None) == ""
    assert normalize_text(np.nan) == ""


def test_nan_text_is_dropped_not_kept_as_literal_nan():
    df = pd.DataFrame({"text": [np.nan, "câu bình thường"], "label": [0, 0]})
    out, stats = clean_dataframe(df, CFG)
    assert "nan" not in out["text"].tolist()
    assert stats["n_dropped_length"] == 1


def test_vihos_loader_empty_content_is_not_literal_nan(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"content": [None, "ok"], "index_spans": ["[]", "[]"]}).to_csv(p, index=True)
    out = to_binary_frame(p, "content", "index_spans", "vihos")
    assert out["text"].tolist() == ["", "ok"]


def test_zero_width_characters_removed_but_emoji_zwj_kept():
    assert normalize_text("đồ​ngu") == "đồngu"
    assert normalize_text("﻿xin chào") == "xin chào"
    family = "👩‍❤️‍👨"
    assert "‍" in normalize_text(family)


def test_zero_width_evasion_gets_same_dedup_key():
    assert dedup_key("đồ​ngu") == dedup_key("đồ ngu".replace(" ", ""))


def test_emoji_only_toxic_text_is_kept():
    df = pd.DataFrame({"text": ["🖕🖕🖕", "câu bình thường số một", "câu bình thường số hai"],
                       "label": [1, 0, 0]})
    out, stats = clean_dataframe(df, CFG)
    assert (out["label"] == 1).sum() == 1
    assert stats["n_dropped_empty_key"] == 0


def test_emoji_only_keys_do_not_collide_with_each_other_or_with_text():
    assert dedup_key("🖕🖕🖕") != dedup_key("👍👍👍")
    assert dedup_key(":)") != dedup_key(":))")
    assert dedup_key("🖕").startswith("~")
    assert not dedup_key("abc").startswith("~")


def test_identical_emoji_texts_are_still_deduplicated():
    df = pd.DataFrame({"text": ["🖕🖕", "🖕 🖕", "câu khác biệt"], "label": [1, 1, 0]})
    out, stats = clean_dataframe(df, CFG)
    assert stats["n_dropped_duplicates"] == 1


def test_cleaning_stats_account_for_every_row():
    df = pd.DataFrame({
        "text": ["🖕", "a", "ói", "ối", "giống nhau", "Giống nhau!", "bình thường", np.nan],
        "label": [1, 0, 1, 0, 0, 0, 0, 0],
    })
    out, stats = clean_dataframe(df, CFG)
    reported = sum(v for k, v in stats.items() if k.startswith("n_dropped"))
    assert stats["n_input"] == stats["n_output"] + reported
    assert stats["n_dropped_conflict_rows"] >= 0


def test_conflict_rows_are_counted_not_only_groups():
    df = pd.DataFrame({"text": ["Đồ ngu", "đồ ngu!!", "đồ ngu .", "câu riêng biệt"], "label": [1, 0, 0, 0]})
    out, stats = clean_dataframe(df, CFG)
    assert stats["n_conflict_groups"] == 1
    assert stats["n_dropped_conflict_rows"] == 3


def test_long_text_is_linear_time():
    s = ("a" * 1000 + " https://x.com/" + "b" * 1000 + " ") * 1000  # ~2 triệu ký tự
    t0 = time.perf_counter()
    normalize_text(s)
    assert time.perf_counter() - t0 < 5.0
