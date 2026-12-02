"""Đánh giá newsfeed trên dữ liệu MÔ PHỎNG: đóng băng cấu hình, chạy các hệ thống, dựng bảng.

Đóng băng: người dùng duyệt bộ sinh, feature, chỉ số và trọng số heuristic bằng cách ghi hash của chúng vào
evaluation.approved_sha256. Đổi bất kỳ mục nào (hoặc seed) thì phải duyệt lại.
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from src.newsfeed.baselines import SYSTEMS
from src.newsfeed.metrics import ranking_metrics

FROZEN_SECTIONS = ("sim", "behaviour", "features", "metrics", "heuristic")


class NotApproved(RuntimeError):
    pass


def freeze_hash(cfg: dict, seed: int) -> str:
    payload = {"seed": seed, **{name: cfg[name] for name in FROZEN_SECTIONS}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def check_approved(cfg: dict, seed: int) -> str:
    current = freeze_hash(cfg, seed)
    if cfg["evaluation"]["approved_sha256"] != current:
        raise NotApproved(
            "Cấu hình newsfeed chưa được duyệt (hoặc đã đổi sau khi duyệt). Xem lại các mục "
            f"{', '.join(FROZEN_SECTIONS)} trong configs/newsfeed.yaml; nếu đồng ý, ghi "
            f"evaluation.approved_sha256: {current}")
    return current


def evaluate_scores(table: pd.DataFrame, cfg: dict, seed: int, systems: dict | None = None) -> dict:
    m = cfg["metrics"]
    return {name: ranking_metrics(table, system(table, cfg, seed), m["ndcg_k"], tuple(m["recall_ks"]), seed)[0]
            for name, system in (systems or SYSTEMS).items()}


def render_table(result: dict, meta: dict) -> str:
    """Mỗi tiêu đề bảng đều mang chữ MÔ PHỎNG."""
    lines = ["# Newsfeed - kết quả trên dữ liệu MÔ PHỎNG", "",
             "Không nói gì về người dùng thật. Xem docs/data_cards/newsfeed_sim.md.",
             f"Seed bộ sinh: {meta['sim_seed']}. Mã: {str(meta['git_commit'])[:7]}. "
             f"Cấu hình đóng băng: {meta['frozen_sha256'][:12]}.",
             f"Baseline tốt nhất chọn trên val: {result['best_baseline_on_val']}.",
             "oracle_reference không phải hệ thống: nó đọc biến ẩn của bộ sinh, chỉ là trần tham chiếu.", ""]
    for split, systems in result["splits"].items():
        first = next(iter(systems.values()))
        columns = [c for c in first if not c.startswith("n_")]
        lines += [f"## MÔ PHỎNG - {split} (phiên có click: {first['n_sessions']}; "
                  f"bị loại: {first['n_sessions_without_click']})", "",
                  "| Hệ thống | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
        lines += [f"| {name} | " + " | ".join(f"{row[c]:.4f}" for c in columns) + " |"
                  for name, row in systems.items()]
        lines.append("")
    return "\n".join(lines)
