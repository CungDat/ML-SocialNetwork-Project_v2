"""Dựng bảng so sánh từ results/*.json (chỉ file reportable=true và có metric phân loại).

Chạy: python scripts/compare.py
Ghi: results/comparison.md. Mọi số trong bảng được đọc từ JSON, không nhập tay.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402

COLUMNS = [
    ("model", "Mô hình"),
    ("dataset", "Dữ liệu"),
    ("split", "Split"),
    ("n", "n"),
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("toxic_f1", "F1 (độc hại)"),
    ("pr_auc", "PR-AUC"),
    ("ece", "ECE"),
]


def _row(path: Path) -> dict | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    meta, m = payload["meta"], payload["metrics"]
    if not meta.get("reportable", False) or "accuracy" not in m:
        return None
    return {
        "name": path.stem,
        "model": meta.get("model", path.stem),
        "dataset": meta.get("dataset", ""),
        "split": meta.get("split", ""),
        "n": m.get("n"),
        "accuracy": m.get("accuracy"),
        "macro_f1": m.get("macro_f1"),
        "toxic_f1": m.get("per_class", {}).get("toxic", {}).get("f1"),
        "pr_auc": m.get("pr_auc"),
        "ece": m.get("ece"),
    }


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def build_table(rows: list[dict]) -> str:
    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "|" + "|".join("---" for _ in COLUMNS) + "|"
    body = ["| " + " | ".join(_fmt(r[k]) for k, _ in COLUMNS) + " |" for r in rows]
    return "\n".join([header, sep, *body]) + "\n"


def main() -> None:
    setup_utf8()
    results = ROOT / load_config("base")["paths"]["results"]
    rows = []
    for p in sorted(results.glob("*.json")):
        r = _row(p)
        if r is not None:
            rows.append(r)
    if not rows:
        raise SystemExit("Không có file results/*.json reportable nào để so sánh.")
    out = results / "comparison.md"
    out.write_text(
        "# Bảng so sánh (tự sinh bởi scripts/compare.py, không sửa tay)\n\n"
        + build_table(rows),
        encoding="utf-8",
    )
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
