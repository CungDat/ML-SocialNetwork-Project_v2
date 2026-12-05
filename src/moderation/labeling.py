"""Gán nhãn vàng: mỗi người một bảng riêng (mù với nhau), rồi ghép vào file mẫu và giải quyết bất đồng.

Không có mô hình nào ở đây: công cụ không được gợi ý nhãn.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src.common.config import load_config

ANNOTATORS = ("a", "b")
SHEET_COLUMNS = ["id", "text", "label", "ambiguous", "note"]


def _read(path: Path) -> pd.DataFrame:
    if not Path(path).exists():
        raise ValueError(f"không thấy {path}")
    return pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = Path(path).with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)  # ghi nguyên tử: mất điện giữa chừng không hỏng bảng


def sheet_path(template: Path, who: str) -> Path:
    if who not in ANNOTATORS:
        raise ValueError(f"người gán phải là một trong {ANNOTATORS}")
    return Path(template).with_name(f"{Path(template).stem}_{who}.csv")


def load_sheet(template: Path, who: str) -> pd.DataFrame:
    base = _read(template)
    path = sheet_path(template, who)
    if not path.exists():
        return base[["id", "text"]].assign(label="", ambiguous="", note="")
    sheet = _read(path)
    if sheet["id"].tolist() != base["id"].tolist() or sheet["text"].tolist() != base["text"].tolist():
        raise ValueError(f"{path.name} không khớp {Path(template).name} (file mẫu đã bị tạo lại?)")
    return sheet[SHEET_COLUMNS]


def _check_label(label: str) -> None:
    if label not in load_config("gold")["labels"]:
        raise ValueError(f"nhãn phải thuộc {load_config('gold')['labels']}")


def record(template: Path, who: str, item_id: str, label: str, ambiguous: bool, note: str) -> None:
    _check_label(label)
    sheet = load_sheet(template, who)
    mask = sheet["id"] == item_id
    if mask.sum() != 1:
        raise ValueError(f"không có câu {item_id}")
    sheet.loc[mask, ["label", "ambiguous", "note"]] = [label, "1" if ambiguous else "", note.strip()]
    _write(sheet, sheet_path(template, who))


def next_unlabeled(sheet: pd.DataFrame) -> int | None:
    todo = (sheet["label"] == "").to_numpy().nonzero()[0]
    return int(todo[0]) if len(todo) else None


def merge(template: Path, force: bool = False) -> pd.DataFrame:
    """Đưa hai bảng riêng vào file mẫu. Cả hai phải gán xong."""
    base = _read(template)
    if not force and (base[["label_a", "label_b", "final_label"]] != "").any().any():
        raise ValueError(f"{Path(template).name} đã có nhãn; dùng --force nếu thật sự muốn ghép lại")
    for who in ANNOTATORS:
        sheet = load_sheet(template, who)
        missing = int((sheet["label"] == "").sum())
        if missing:
            raise ValueError(f"người {who} còn {missing} câu chưa gán")
        base[f"label_{who}"] = sheet["label"].to_numpy()
        base[f"ambiguous_{who}"] = sheet["ambiguous"].to_numpy()
        notes = sheet["note"].map(lambda n: f"[{who}] {n}" if n else "")
        base["notes"] = notes.to_numpy() if who == "a" else (base["notes"] + " " + notes).str.strip()
    base["final_label"] = ""
    _write(base, template)
    return base


def disagreements(df: pd.DataFrame) -> pd.DataFrame:
    both = (df["label_a"] != "") & (df["label_b"] != "")
    return df[both & (df["label_a"] != df["label_b"])]


def resolve(template: Path, item_id: str, label: str) -> None:
    _check_label(label)
    base = _read(template)
    mask = base["id"] == item_id
    if mask.sum() != 1:
        raise ValueError(f"không có câu {item_id}")
    base.loc[mask, "final_label"] = label
    _write(base, template)
