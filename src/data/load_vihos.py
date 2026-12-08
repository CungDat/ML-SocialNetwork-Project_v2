"""Nạp ViHOS (MIT) thành dữ liệu phân loại nhị phân.

Nhãn câu suy ra từ cột `index_spans`: có span bị xúc phạm (danh sách không rỗng) = 1, còn lại = 0.
Đây là giả định của dự án (xem docs/data_cards/vihos.md), không phải nhãn gốc của ViHOS.

Gộp train + dev + test gốc rồi chia lại bằng make_splits, để tuân thủ quy tắc
"mọi split đi qua make_splits" trong docs/QUY_TAC_DU_AN.md.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from src.common.config import ROOT, load_config
from src.data.preprocess import clean_dataframe
from src.data.split import loose_key_overlap, make_splits


def parse_spans(raw: object) -> list[int]:
    """Chuỗi như "[9, 10]" -> [9, 10]. Giá trị rỗng/không hợp lệ -> []."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    s = str(raw).strip()
    if not s:
        return []
    value = ast.literal_eval(s)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"index_spans không phải danh sách: {raw!r}")
    return [int(i) for i in value]


def to_binary_frame(csv_path: Path, text_col: str, spans_col: str, source: str) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, encoding="utf-8")
    missing = {text_col, spans_col} - set(raw.columns)
    if missing:
        raise ValueError(f"{csv_path} thiếu cột {sorted(missing)}")
    out = pd.DataFrame(
        {
            "text": raw[text_col].fillna("").astype(str),  # ô rỗng -> "" (bị lọc), không thành "nan"
            "label": raw[spans_col].map(lambda v: int(len(parse_spans(v)) > 0)),
            "source": source,
        }
    )
    return out


def load_vihos_raw(cfg: dict | None = None, root: Path | None = None) -> pd.DataFrame:
    """Đọc và gộp các file ViHOS theo configs/data.yaml (không chia, không làm sạch)."""
    cfg = cfg or load_config("data")
    v = cfg["vihos"]
    base = root if root is not None else ROOT / v["root"]
    frames = [
        to_binary_frame(base / rel, v["text_column"], v["spans_column"], v["source"])
        for rel in v["files"]
    ]
    return pd.concat(frames, ignore_index=True)


def build_vihos_splits(cfg: dict | None = None, root: Path | None = None) -> tuple[dict, dict]:
    """Trả (splits, thống_kê). splits: train/val/test có cột text, label, source, _key."""
    cfg = cfg or load_config("data")
    raw = load_vihos_raw(cfg, root)
    clean, stats = clean_dataframe(raw, cfg, text_col="text", label_col="label")
    sp = cfg["split"]
    splits = make_splits(
        clean,
        label_col="label",
        source_col="source",
        ratios=(sp["train"], sp["val"], sp["test"]),
        holdout_sources=sp.get("holdout_sources") or None,
        seed=cfg_seed(),
    )
    stats["split_sizes"] = {k: int(len(v)) for k, v in splits.items()}
    stats["loose_key_overlap"] = loose_key_overlap(splits)
    return splits, stats


def cfg_seed() -> int:
    return int(load_config("base")["seed"])
