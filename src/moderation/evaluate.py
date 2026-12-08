"""Đánh giá + ghi báo cáo. Nguồn duy nhất của số liệu trong báo cáo.

write_report ghi results/<name>.json; nếu synthetic=True thì ép vào results/smoke/
để không bao giờ lẫn vào số liệu báo cáo.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
)

from src.common.config import ROOT, load_config


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """ECE theo độ tin cậy của lớp dự đoán. probs: (n, k) hoặc (n,) cho nhị phân (P(lớp 1))."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 1:
        if probs.size and (probs.min() < 0 or probs.max() > 1):
            raise ValueError("Xác suất P(lớp 1) phải nằm trong [0, 1].")
        probs = np.stack([1 - probs, probs], axis=1)
    elif probs.size and (
        probs.min() < 0 or probs.max() > 1 or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)
    ):
        raise ValueError("Mỗi hàng xác suất phải nằm trong [0, 1] và có tổng bằng 1.")
    y_true = np.asarray(y_true)
    if len(y_true) != len(probs):
        raise ValueError(f"y_true ({len(y_true)}) và probs ({len(probs)}) khác độ dài.")
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def classification_metrics(y_true, y_pred, labels: list[int], names: list[str], probs=None) -> dict:
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    present = sup > 0  # lớp vắng mặt trong y_true không được kéo macro-F1 về 0
    out = {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "macro_f1": float(np.mean(f1[present])) if present.any() else 0.0,
        "n_absent_classes": int((~present).sum()),
        "per_class": {
            names[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "support": int(sup[i]),
            }
            for i in range(len(labels))
        },
    }
    if probs is not None:
        probs = np.asarray(probs, dtype=float)
        out["ece"] = expected_calibration_error(probs, y_true)
        if len(labels) == 2:
            pos = probs if probs.ndim == 1 else probs[:, 1]
            out["pr_auc"] = float(average_precision_score(y_true, pos))
    return out


_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _json_default(o):
    """Cho phép scalar/mảng numpy trong metrics."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Không serialize được {type(o).__name__}")


# Những đường dẫn quyết định ra số liệu. Thay đổi ở results/ hay docs/ không làm mã "bẩn".
CODE_PATHS = ("src", "services", "scripts", "configs", "tasks.py", "requirements*.txt")
PROVENANCE_FILE = "PROVENANCE.json"  # đi kèm gói mã gửi lên Colab (không có git ở đó)


def git_info() -> dict:
    """Commit của mã đã sinh số liệu + mã có thay đổi chưa commit không (kể cả file chưa theo dõi).

    Không có git: dùng PROVENANCE.json của gói mã (scripts/make_colab_bundle.py); không có nữa thì 'unknown'.
    """
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    top = run("rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != ROOT.resolve():
        bundle = ROOT / PROVENANCE_FILE
        if bundle.exists():
            data = json.loads(bundle.read_text(encoding="utf-8"))
            return {"git_commit": data["git_commit"], "git_dirty": data["git_dirty"], "provenance": "bundle"}
        return {"git_commit": "unknown", "git_dirty": None}
    commit = run("rev-parse", "HEAD") or "unknown"
    status = run("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
    return {"git_commit": commit, "git_dirty": bool(status) if status is not None else None}


def _config_sha256() -> str:
    h = hashlib.sha256()
    for p in sorted((ROOT / "configs").glob("*.yaml")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()


def write_report(name: str, metrics: dict, meta: dict) -> Path:
    """meta bắt buộc: dataset (str), split (str), synthetic (bool). Ghi kèm seed, thời gian, commit, hash config.

    synthetic=True vào results/smoke/. Ngoại lệ (docs/QUY_TAC_DU_AN.md quy tắc 2): meta["simulated_report"]=True, dataset
    thuộc `simulation_datasets`, có sim_seed và mã đã commit -> results/simulated/, gắn nhãn MÔ PHỎNG.

    Bảo vệ ở phía code (không chỉ dựa vào người gọi): synthetic phải là bool; dataset thuộc
    `synthetic_datasets` trong base.yaml không được khai synthetic=False; tên file không được thoát thư mục.
    """
    for k in ("dataset", "split", "synthetic"):
        if k not in meta:
            raise ValueError(f"meta thiếu khóa bắt buộc: {k}")
    if not isinstance(meta["synthetic"], bool):
        raise ValueError(f"meta['synthetic'] phải là bool, nhận {meta['synthetic']!r}")
    if not _NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError(f"Tên báo cáo không hợp lệ: {name!r}")
    base = load_config("base")
    if not meta["synthetic"] and str(meta["dataset"]).lower() in {
        s.lower() for s in base.get("synthetic_datasets", [])
    }:
        raise ValueError(
            f"Dataset {meta['dataset']!r} là dữ liệu mẫu/tổng hợp: phải khai synthetic=True "
            "(kết quả sẽ vào results/smoke/)."
        )
    paths = base["paths"]
    folder = paths["smoke_results"] if meta["synthetic"] else paths["results"]
    code = git_info()
    extra: dict = {}
    if "simulated_report" in meta:
        if meta["simulated_report"] is not True or not meta["synthetic"]:
            raise ValueError("simulated_report chỉ nhận True và chỉ cho dữ liệu synthetic=True")
        if meta["dataset"] not in base.get("simulation_datasets", []):
            raise ValueError(f"Dataset {meta['dataset']!r} không nằm trong simulation_datasets")
        if type(meta.get("sim_seed")) is not int:
            raise ValueError("báo cáo mô phỏng cần sim_seed (số nguyên)")
        if code["git_dirty"] is not False:
            raise ValueError("báo cáo mô phỏng cần mã đã commit sạch")
        folder = paths["simulated_results"]
        extra = {"label": "MÔ PHỎNG"}
    out_dir = ROOT / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            **meta,
            "seed": base["seed"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "reportable": not meta["synthetic"],
            **code,
            **extra,
            "config_sha256": _config_sha256(),
        },
        "metrics": metrics,
    }
    path = out_dir / f"{name}.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )
    return path
