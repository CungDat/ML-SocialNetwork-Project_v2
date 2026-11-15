"""Chia train/val/test chống rò rỉ.

Yêu cầu: đầu vào đã qua clean_dataframe (có cột _key, mỗi key một dòng).
- Mặc định chia phân tầng theo nhãn.
- holdout_sources: các nguồn chỉ được nằm ở test (đo domain shift, vd "gold").
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def make_splits(
    df: pd.DataFrame,
    label_col: str = "label",
    source_col: str | None = None,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    holdout_sources: list[str] | None = None,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    if "_key" not in df.columns:
        raise ValueError("Cần chạy clean_dataframe trước (thiếu cột _key).")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Tổng tỉ lệ phải bằng 1.")
    tr, va, te = ratios
    if holdout_sources and not source_col:
        # Trước đây bị bỏ qua âm thầm: gold lọt vào train mà assert_no_leakage vẫn xanh.
        raise ValueError("holdout_sources cần source_col (cột nguồn), nhưng source_col=None.")
    if source_col and source_col not in df.columns:
        raise ValueError(f"Không có cột nguồn {source_col!r} trong dữ liệu.")
    # Kết quả chỉ phụ thuộc nội dung + seed, không phụ thuộc thứ tự dòng đầu vào.
    df = df.sort_values("_key", kind="mergesort").reset_index(drop=True)

    held = None
    pool = df
    if holdout_sources and source_col:
        is_held = df[source_col].isin(holdout_sources)
        held, pool = df[is_held], df[~is_held]

    try:
        train_val, test = train_test_split(
            pool, test_size=te, stratify=pool[label_col], random_state=seed
        )
        train, val = train_test_split(
            train_val,
            test_size=va / (tr + va),
            stratify=train_val[label_col],
            random_state=seed,
        )
    except ValueError as e:
        counts = pool[label_col].value_counts().to_dict()
        raise ValueError(
            f"Không chia phân tầng được: mỗi lớp cần đủ mẫu để có mặt ở cả train/val/test "
            f"(thường >=5 mẫu mỗi lớp với tỉ lệ {ratios}). Số mẫu mỗi lớp: {counts}. Lỗi gốc: {e}"
        ) from e
    if held is not None and len(held):
        test = pd.concat([test, held])  # chỉ nối khi có dữ liệu, tránh đổi dtype nhãn
    splits = {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
    assert_no_leakage(splits)
    return splits


def loose_key_overlap(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Số khóa RỘNG (bỏ dấu) trùng giữa từng cặp split: gần-trùng do gõ không dấu. Chỉ để báo cáo."""
    if any("_loose_key" not in d.columns for d in splits.values()):
        return {}
    names = list(splits)
    return {
        f"{a}&{b}": len(set(splits[a]["_loose_key"]) & set(splits[b]["_loose_key"]))
        for i, a in enumerate(names)
        for b in names[i + 1:]
    }


def assert_no_leakage(splits: dict[str, pd.DataFrame]) -> None:
    """Không được có cùng dedup_key ở hai split khác nhau."""
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(splits[a]["_key"]) & set(splits[b]["_key"])
            if overlap:
                raise AssertionError(
                    f"Rò rỉ dữ liệu: {len(overlap)} key trùng giữa {a} và {b}, vd {list(overlap)[:3]}"
                )
