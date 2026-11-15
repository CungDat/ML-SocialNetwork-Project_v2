"""Tiền xử lý văn bản tiếng Việt mạng xã hội.

Hai dạng chuẩn hóa:
- normalize_text: dùng làm input cho model (giữ dấu, giữ hoa/thường theo config).
- dedup_key: khóa khử trùng/kiểm tra rò rỉ (bỏ dấu, hạ chữ, chỉ giữ chữ-số) -> bắt cả
  bản sao khác dấu/dấu câu.
"""
from __future__ import annotations

import re
import unicodedata

import pandas as pd

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
WS_RE = re.compile(r"\s+")
# Ký tự không hiển thị dùng để né bộ lọc ("đồ​ngu"). Không gồm ZWJ (‍) vì emoji ghép cần nó.
ZERO_WIDTH_RE = re.compile("[​‌⁠﻿]")


def _is_missing(value: object) -> bool:
    return value is None or value is pd.NA or (isinstance(value, float) and value != value)


def _collapse_repeats(text: str, max_run: int) -> str:
    # "ngooooo" -> "ngoo" (max_run=2). Áp cho mọi ký tự chữ, không đụng chữ số/dấu câu.
    return re.sub(r"([^\W\d_])\1{%d,}" % max_run, lambda m: m.group(1) * max_run, text)


def normalize_text(text: str, cfg: dict | None = None) -> str:
    cfg = cfg or {}
    if _is_missing(text):  # NaN/None/pd.NA -> rỗng, không phải chuỗi "nan"
        return ""
    s = str(text)
    if cfg.get("nfc", True):
        s = unicodedata.normalize("NFC", s)
    if cfg.get("strip_zero_width", True):
        s = ZERO_WIDTH_RE.sub("", s)
    if cfg.get("strip_urls", True):
        s = URL_RE.sub(" ", s)
    if cfg.get("strip_mentions", True):
        s = MENTION_RE.sub(" ", s)
    run = cfg.get("collapse_repeats_max_run", 2)
    if run:
        s = _collapse_repeats(s, run)
    if cfg.get("lowercase", False):
        s = s.lower()
    return WS_RE.sub(" ", s).strip()


def strip_accents(text: str) -> str:
    s = unicodedata.normalize("NFD", text)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def _key(text: str, cfg: dict | None, accents: bool) -> str:
    s = normalize_text(text, {**(cfg or {}), "lowercase": True})
    key = re.sub(r"[\W_]+", "", s if accents else strip_accents(s))
    run = (cfg or {}).get("collapse_repeats_max_run", 2)
    if run:  # bỏ dấu câu có thể tạo chuỗi lặp mới ("a:aa" -> "aaa"): gộp lại để khóa idempotent
        key = _collapse_repeats(key, run)
    if key:
        return key
    # Văn bản chỉ gồm emoji/dấu câu: khóa là chính chuỗi (tiền tố "~" không thể trùng khóa chữ-số),
    # để không bị loại âm thầm (vd "🖕🖕🖕" là tín hiệu độc hại).
    return "~" + WS_RE.sub("", s) if s else ""


def dedup_key(text: str, cfg: dict | None = None) -> str:
    """Khóa khử trùng CHÍNH XÁC: lowercase + NFC + bỏ dấu câu/khoảng trắng, GIỮ dấu tiếng Việt.

    Dùng để khử trùng và phát hiện nhãn mâu thuẫn. Không gộp ma/má/mà/mả/mã/mạ.
    """
    return _key(text, cfg, accents=True)


def loose_key(text: str, cfg: dict | None = None) -> str:
    """Khóa RỘNG (bỏ cả dấu tiếng Việt): bắt người dùng gõ không dấu. Chỉ để đo chồng lấn gần-trùng
    giữa các split (xem split.loose_key_overlap), không dùng để loại dòng."""
    return _key(text, cfg, accents=False)


def clean_dataframe(df: pd.DataFrame, cfg: dict, text_col: str = "text", label_col: str = "label"):
    """Chuẩn hóa + lọc độ dài + khử trùng theo dedup_key.

    Trùng key mà nhãn mâu thuẫn -> loại bỏ toàn bộ nhóm (nhãn không đáng tin).
    Trả (df_sạch, thống_kê) - thống kê dùng cho data card.
    """
    pcfg = cfg.get("preprocess", cfg)
    stats = {"n_input": int(len(df))}
    out = df.copy()
    out[text_col] = out[text_col].map(lambda t: normalize_text(t, pcfg))
    lo, hi = pcfg.get("min_chars", 2), pcfg.get("max_chars", 2000)
    mask = out[text_col].str.len().between(lo, hi)
    stats["n_dropped_length"] = int((~mask).sum())
    out = out[mask].copy()
    out["_key"] = out[text_col].map(lambda t: dedup_key(t, pcfg))
    out["_loose_key"] = out[text_col].map(lambda t: loose_key(t, pcfg))
    nonempty = out["_key"].str.len() > 0
    stats["n_dropped_empty_key"] = int((~nonempty).sum())
    out = out[nonempty].copy()

    # Khi khử trùng giữ bản đầu tiên: ưu tiên dòng thuộc nguồn holdout (vd gold) để test vàng không bị rút
    # âm thầm chỉ vì một bản trùng của nguồn train đứng trước.
    prio = cfg.get("split", {}).get("holdout_sources") or []
    src_col = cfg.get("source_col")
    if prio and src_col and src_col in out.columns:
        out = out.assign(_not_prio=~out[src_col].isin(prio)).sort_values(
            "_not_prio", kind="mergesort").drop(columns="_not_prio")

    nun = out.groupby("_key")[label_col].nunique()
    conflict_keys = set(nun[nun > 1].index)
    stats["n_conflict_groups"] = len(conflict_keys)
    in_conflict = out["_key"].isin(conflict_keys)
    stats["n_dropped_conflict_rows"] = int(in_conflict.sum())
    out = out[~in_conflict]
    before = len(out)
    out = out.drop_duplicates("_key", keep="first")
    stats["n_dropped_duplicates"] = int(before - len(out))
    stats["n_output"] = int(len(out))
    # Mọi dòng bị loại đều phải được tính: n_input = n_output + tổng các n_dropped_*
    dropped = sum(v for k, v in stats.items() if k.startswith("n_dropped"))
    if stats["n_input"] != stats["n_output"] + dropped:
        raise AssertionError(f"Thống kê làm sạch không cộng khớp: {stats}")
    return out.reset_index(drop=True), stats
