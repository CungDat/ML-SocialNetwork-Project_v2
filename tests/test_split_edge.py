"""Trường hợp biên của split (REVIEW F-10, F-11)."""
import pandas as pd
import pytest

from src.data.preprocess import clean_dataframe
from src.data.split import make_splits

CFG = {"preprocess": {"min_chars": 2, "max_chars": 2000}}


def _splittable(n_per_class=40, classes=(0, 1)):
    rows = [{"text": f"mẫu lớp {c} số {i} xyz{i}", "label": c, "source": "voz" if i % 2 else "gold"}
            for c in classes for i in range(n_per_class)]
    df, _ = clean_dataframe(pd.DataFrame(rows), CFG)
    return df


def test_holdout_without_source_col_is_an_error():
    with pytest.raises(ValueError, match="source_col"):
        make_splits(_splittable(), holdout_sources=["gold"], seed=1)


def test_unknown_source_col_is_an_error():
    with pytest.raises(ValueError, match="cột nguồn"):
        make_splits(_splittable(), source_col="khong_co", seed=1)


def test_split_is_invariant_to_input_row_order():
    df = _splittable()
    a = make_splits(df, seed=3)
    b = make_splits(df.sample(frac=1.0, random_state=99).reset_index(drop=True), seed=3)
    for name in ("train", "val", "test"):
        assert a[name]["_key"].tolist() == b[name]["_key"].tolist(), name


def test_holdout_split_is_also_order_invariant():
    df = _splittable()
    a = make_splits(df, source_col="source", holdout_sources=["gold"], seed=5)
    b = make_splits(df.sample(frac=1.0, random_state=1).reset_index(drop=True),
                    source_col="source", holdout_sources=["gold"], seed=5)
    assert sorted(a["test"]["_key"]) == sorted(b["test"]["_key"])


def test_tiny_class_error_is_actionable():
    df = _splittable(n_per_class=3, classes=(0, 1, 2))
    with pytest.raises(ValueError) as e:
        make_splits(df, seed=1)
    msg = str(e.value)
    assert "mỗi lớp" in msg and "{0: 3, 1: 3, 2: 3}" in msg.replace("np.int64(", "").replace(")", "")


def test_dedup_prefers_holdout_source_row():
    cfg = {**CFG, "source_col": "source", "split": {"holdout_sources": ["gold"]}}
    df = pd.DataFrame({"text": ["câu trùng chính xác", "câu trùng chính xác", "câu khác biệt"],
                       "label": [0, 0, 1], "source": ["voz", "gold", "voz"]})
    out, _ = clean_dataframe(df, cfg)
    assert out.loc[out["text"] == "câu trùng chính xác", "source"].tolist() == ["gold"]


def test_dedup_without_holdout_config_keeps_first_row():
    df = pd.DataFrame({"text": ["câu trùng chính xác", "câu trùng chính xác"], "label": [0, 0],
                       "source": ["voz", "gold"]})
    out, _ = clean_dataframe(df, CFG)
    assert out["source"].tolist() == ["voz"]
