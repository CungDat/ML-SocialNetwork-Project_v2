"""Đánh giá pipeline đầy đủ (Slice 2.5): rule + P(độc hại) đã hiệu chỉnh + decision engine, trên văn bản có nhãn nhị phân.

Hai mức "bị gắn cờ", vì pipeline cho hành động chứ không cho nhãn:
- any_action : hành động khác ALLOW (gồm LABEL/DEMOTE/REVIEW/REMOVE).
- hard_action: REVIEW hoặc REMOVE (nội dung bị ẩn/gỡ hoặc chờ moderator).
Kèm phân bố hành động và tỉ lệ độc hại thật trong từng hành động (độ "sạch" của mỗi mức can thiệp).
Kết quả chỉ có nghĩa theo `thresholds_status`: placeholder = ngưỡng chưa chọn trên gold.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from src.moderation.decision import DecisionEngine
from src.moderation.rules import RuleSet

HARD_ACTIONS = ("REVIEW", "REMOVE")


def _confusion(flag: np.ndarray, y: np.ndarray) -> dict:
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    n = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / n if n else None}


def evaluate_pipeline(
    engine: DecisionEngine,
    ruleset: RuleSet,
    p_toxic: Iterable[float],
    texts: list[str],
    labels,
    thresholds_status: str,
    is_new_account: bool = False,
    model_version: str | None = None,
) -> dict:
    p = np.asarray(list(p_toxic), dtype=float)
    y = np.asarray(labels).astype(int)
    if not (len(p) == len(texts) == len(y)):
        raise ValueError("p_toxic, texts và labels phải cùng độ dài")
    if len(y) == 0:
        raise ValueError("Không có mẫu để đánh giá")
    decisions = [engine.decide_text(t, float(pi), ruleset, is_new_account, model_version)
                 for t, pi in zip(texts, p)]
    actions = np.array([d.action for d in decisions])
    any_flag = actions != "ALLOW"
    hard_flag = np.isin(actions, HARD_ACTIONS)
    by_action = {}
    for a in engine.policy["actions"]:
        m = actions == a
        by_action[a] = {"n": int(m.sum()), "toxic_rate": float(y[m].mean()) if m.any() else None}
    labels_n: dict[str, int] = {}
    for d in decisions:
        labels_n[d.label] = labels_n.get(d.label, 0) + 1
    return {
        "evaluated": True,
        "n": int(len(y)),
        "n_rules": len(ruleset.rules),
        "thresholds_status": thresholds_status,
        "is_new_account": bool(is_new_account),
        "config_hash": engine.config_hash,
        "any_action": _confusion(any_flag, y),
        "hard_action": _confusion(hard_flag, y),
        "actions": by_action,
        "labels": labels_n,
        "label_source_rule": int(sum(d.trace["label_source"] == "rule" for d in decisions)),
    }
