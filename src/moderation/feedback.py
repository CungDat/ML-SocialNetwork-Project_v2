"""Nhãn moderator -> tập phản hồi cho retrain (Slice 4.1).

Làm sạch như dữ liệu train, và loại mọi thứ chạm vào val/test/gold (khóa chính xác hoặc khóa rộng).
Nhãn phản hồi KHÔNG phải test vàng. Chỉ nội dung từng vào hàng đợi mới có nhãn (thiên lệch chọn mẫu).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common.config import ROOT, load_config
from src.data.preprocess import dedup_key, loose_key, normalize_text

REQUIRED = ("case_id", "text", "label", "action", "moderator_id", "reviewed_at", "machine_action",
            "machine_label", "machine_degraded", "machine_p_toxic")
COLUMNS = ("text", "label", "moderation_label", "source", "_key", "_loose_key", "case_id", "reviewed_at",
           "action", "machine_action", "machine_label", "machine_degraded", "machine_p_toxic")


def validate_feedback_config(cfg: dict, policy: dict) -> None:
    mapping = cfg["binary_label"]
    neutral = policy.get("neutral_label", "CLEAN")
    if set(mapping) != set(policy["labels"]):
        raise ValueError(f"feedback.binary_label cần đúng các nhãn {policy['labels']}")
    if any(mapping[lab] != (0 if lab == neutral else 1) for lab in mapping):
        raise ValueError(f"feedback.binary_label: {neutral} phải là 0, các nhãn còn lại là 1")
    if not 1 <= cfg["page_size"] <= cfg["max_page_size"]:
        raise ValueError("feedback: cần 1 <= page_size <= max_page_size")
    if cfg["on_train_conflict"] not in ("feedback_wins", "drop_both"):
        raise ValueError("feedback.on_train_conflict phải là feedback_wins hoặc drop_both")


def gold_files() -> list[Path]:
    """Mọi file gold có thể đang có trên máy (theo configs/gold.yaml)."""
    paths = load_config("gold")["paths"]
    return [ROOT / paths[k] for k in ("to_label", "dev", "test")]


def forbidden_keys(splits: dict[str, pd.DataFrame], gold_paths: list[Path], text_col: str,
                   preprocess_cfg: dict) -> tuple[set, set, list[str]]:
    """Khóa của mọi tập dùng để đánh giá: val, test và các file gold đang có."""
    exact: set[str] = set()
    loose: set[str] = set()
    sources: list[str] = []
    for name in ("val", "test"):
        exact |= set(splits[name]["_key"])
        loose |= set(splits[name]["_loose_key"])
        sources.append(f"vihos_{name}")
    for path in gold_paths:
        if not Path(path).exists():
            continue
        df = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
        if text_col not in df.columns:
            raise ValueError(f"{path} không có cột {text_col!r}; không thể bảo đảm gold không lọt vào train")
        for text in df[text_col]:
            cleaned = normalize_text(text, preprocess_cfg)
            exact.add(dedup_key(cleaned, preprocess_cfg))
            loose.add(loose_key(cleaned, preprocess_cfg))
        sources.append(Path(path).name)
    exact.discard("")
    loose.discard("")
    return exact, loose, sources


def build_feedback(rows: list[dict], cfg: dict, data_cfg: dict, exact_forbidden: set, loose_forbidden: set,
                   demo: bool = False) -> tuple[pd.DataFrame, dict]:
    mapping = cfg["binary_label"]
    for r in rows:
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise ValueError(f"bản ghi review thiếu {missing}")
        if r["label"] not in mapping:
            raise ValueError(f"case {r['case_id']}: nhãn không biết {r['label']!r}")
    pre = data_cfg["preprocess"]
    stats: dict = {"n_input": len(rows), "demo": bool(demo)}
    df = pd.DataFrame(rows, columns=list(REQUIRED))

    excluded = {m.strip().lower() for m in cfg["excluded_moderators"]}
    trial = df["moderator_id"].map(lambda m: str(m).strip().lower() in excluded).astype(bool)
    if demo:
        trial &= False
    stats["n_dropped_trial_moderator"] = int(trial.sum())
    df = df[~trial].copy()

    df["moderation_label"] = df["label"]
    df["label"] = df["label"].map(mapping).astype("int64")
    df["source"] = "feedback"
    df["text"] = df["text"].map(lambda t: normalize_text(t, pre))
    ok = df["text"].str.len().between(pre["min_chars"], pre["max_chars"]) if len(df) else df["text"].astype(bool)
    stats["n_dropped_length"] = int((~ok).sum())
    df = df[ok].copy()
    df["_key"] = df["text"].map(lambda t: dedup_key(t, pre)).astype(str)
    df["_loose_key"] = df["text"].map(lambda t: loose_key(t, pre)).astype(str)

    overlap = df["_key"].isin(exact_forbidden) | df["_loose_key"].isin(loose_forbidden)
    stats["n_dropped_eval_overlap"] = int(overlap.sum())
    df = df[~overlap]

    distinct = df.groupby("_key")["label"].nunique()
    conflicts = set(distinct[distinct > 1].index)
    bad = df["_key"].isin(conflicts)
    stats["n_conflict_groups"] = len(conflicts)
    stats["n_dropped_conflict_rows"] = int(bad.sum())
    df = df[~bad]

    before = len(df)
    df = df.sort_values(["reviewed_at", "case_id"], kind="mergesort").drop_duplicates("_key", keep="last")
    stats["n_dropped_duplicates"] = before - len(df)
    df = df.sort_values("case_id", kind="mergesort").reset_index(drop=True)[list(COLUMNS)]

    stats["n_output"] = len(df)
    dropped = sum(v for k, v in stats.items() if k.startswith("n_dropped"))
    if stats["n_input"] != stats["n_output"] + dropped:
        raise AssertionError(f"Thống kê phản hồi không cộng khớp: {stats}")
    stats["label_counts"] = {k: int(v) for k, v in sorted(df["moderation_label"].value_counts().items())}
    stats["machine_action_counts"] = {k: int(v) for k, v in sorted(df["machine_action"].value_counts().items())}
    return df, stats
