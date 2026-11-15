"""Test loader ViHOS trên dữ liệu giả tạo trong tmp_path (không dùng dữ liệu thật, không báo cáo)."""
import copy

import pandas as pd
import pytest

from src.data.load_vihos import (
    build_vihos_splits,
    load_vihos_raw,
    parse_spans,
    to_binary_frame,
)
from src.data.split import assert_no_leakage

CFG = {
    "preprocess": {"min_chars": 2, "max_chars": 2000, "collapse_repeats_max_run": 2},
    "split": {"train": 0.70, "val": 0.15, "test": 0.15, "holdout_sources": []},
    "vihos": {
        "root": "unused",
        "files": ["a.csv", "b.csv"],
        "text_column": "content",
        "spans_column": "index_spans",
        "source": "vihos",
    },
}


def _write(path, rows):
    # Giống file thật: cột chỉ số không tên đứng đầu (index=True).
    df = pd.DataFrame(rows, columns=["content", "index_spans"])
    df.to_csv(path, index=True, encoding="utf-8")


def _fixture(tmp_path, n=120):
    rows_a, rows_b = [], []
    for i in range(n):
        spans = "[9, 10]" if i % 2 else "[]"
        rows_a.append((f"bình luận số {i} nội dung abc{i}", spans))
        rows_b.append((f"bình luận thứ hai {i} xyz{i}", "[]" if i % 3 else "[1]"))
    _write(tmp_path / "a.csv", rows_a)
    _write(tmp_path / "b.csv", rows_b)
    return tmp_path


def test_parse_spans():
    assert parse_spans("[9, 10]") == [9, 10]
    assert parse_spans("[]") == []
    assert parse_spans("") == []
    assert parse_spans(None) == []
    with pytest.raises(ValueError):
        parse_spans("123")


def test_label_from_spans(tmp_path):
    p = tmp_path / "x.csv"
    _write(p, [("có xúc phạm", "[3]"), ("sạch", "[]")])
    out = to_binary_frame(p, "content", "index_spans", "vihos")
    assert out["label"].tolist() == [1, 0]
    assert set(out.columns) == {"text", "label", "source"}
    assert (out["source"] == "vihos").all()


def test_load_raw_concatenates_files(tmp_path):
    root = _fixture(tmp_path)
    raw = load_vihos_raw(CFG, root=root)
    assert len(raw) == 240
    assert set(raw["label"].unique()) == {0, 1}


def test_build_splits_no_leakage_and_sizes(tmp_path):
    root = _fixture(tmp_path)
    splits, stats = build_vihos_splits(CFG, root=root)
    assert_no_leakage(splits)
    assert set(splits) == {"train", "val", "test"}
    assert stats["split_sizes"]["train"] > stats["split_sizes"]["test"] > 0
    for df in splits.values():
        assert {"text", "label", "source", "_key"} <= set(df.columns)


def test_build_splits_deterministic(tmp_path):
    root = _fixture(tmp_path)
    a, _ = build_vihos_splits(CFG, root=root)
    b, _ = build_vihos_splits(CFG, root=root)
    assert a["test"]["_key"].tolist() == b["test"]["_key"].tolist()


def test_missing_column_raises(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["x"], "spans": ["[]"]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        to_binary_frame(p, "content", "index_spans", "vihos")
