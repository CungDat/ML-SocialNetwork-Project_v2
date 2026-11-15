import pandas as pd
import pytest

from src.data.preprocess import clean_dataframe
from src.data.split import assert_no_leakage, make_splits

CFG = {"preprocess": {"min_chars": 2, "max_chars": 2000}}


def _df(n=200, with_source=False):
    rows = []
    for i in range(n):
        rows.append({"text": f"câu số {i} loại bình thường abc{i}", "label": 0,
                     "source": "voz" if i % 2 else "gold"})
        rows.append({"text": f"câu số {i} loại độc hại xyz{i}", "label": 1,
                     "source": "voz" if i % 2 else "gold"})
    return pd.DataFrame(rows)


def test_splits_disjoint_and_stratified():
    df, _ = clean_dataframe(_df(), CFG)
    s = make_splits(df, seed=1)
    assert_no_leakage(s)
    total = sum(len(v) for v in s.values())
    assert total == len(df)
    for v in s.values():
        assert abs(v["label"].mean() - 0.5) < 0.1


def test_split_deterministic_with_seed():
    df, _ = clean_dataframe(_df(), CFG)
    a = make_splits(df, seed=7)["test"]["_key"].tolist()
    b = make_splits(df, seed=7)["test"]["_key"].tolist()
    assert a == b


def test_holdout_source_only_in_test():
    df, _ = clean_dataframe(_df(), CFG)
    s = make_splits(df, source_col="source", holdout_sources=["gold"], seed=1)
    assert "gold" not in set(s["train"]["source"]) | set(s["val"]["source"])
    assert "gold" in set(s["test"]["source"])


def test_leakage_detected():
    df, _ = clean_dataframe(_df(20), CFG)
    leaky = {"train": df.iloc[:10], "val": df.iloc[5:15], "test": df.iloc[15:]}
    with pytest.raises(AssertionError):
        assert_no_leakage(leaky)


def test_requires_clean_first():
    with pytest.raises(ValueError):
        make_splits(_df(10))
