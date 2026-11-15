"""Đo tầng rule (Slice 2.4): precision/recall như bộ phát hiện độc hại, và recall trước kiểu né tránh.

- evaluate_rules: trên văn bản có nhãn nhị phân (vd ViHOS test), có hit = dự đoán độc hại.
- evasion_recall: mỗi rule nhúng vào câu dẫn vô hại rồi biến đổi đúng từ đích; đo tỉ lệ vẫn bắt đúng rule.
  Dữ liệu câu dẫn là tổng hợp nên báo cáo của nó nằm ở results/smoke (synthetic=True), không dùng làm số liệu báo cáo.
- Rule rỗng thì không có gì để đo: trả evaluated=False kèm lý do, không bao giờ trả số 0 trông như kết quả.
"""
from __future__ import annotations

import numpy as np

from src.moderation.adversarial import perturb, validate_adversarial_config
from src.moderation.rules import RuleSet


def _empty(reason: str) -> dict:
    return {"evaluated": False, "reason": reason}


def evaluate_rules(ruleset: RuleSet, texts: list[str], labels) -> dict:
    if not ruleset.rules:
        return _empty("configs/rules.yaml chưa có rule nào")
    y = np.asarray(labels).astype(int)
    if len(texts) != len(y):
        raise ValueError("texts và labels khác độ dài")
    hits = [ruleset.match(t) for t in texts]
    pred = np.array([1 if h else 0 for h in hits])
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    by_label: dict[str, int] = {}
    by_rule: dict[str, dict] = {}
    for h_list, yi in zip(hits, y):
        for rid in {h.rule_id for h in h_list}:
            d = by_rule.setdefault(rid, {"hits": 0, "on_toxic": 0, "on_clean": 0})
            d["hits"] += 1
            d["on_toxic" if yi == 1 else "on_clean"] += 1
        for lab in {h.label for h in h_list}:
            by_label[lab] = by_label.get(lab, 0) + 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {
        "evaluated": True, "n": int(len(y)), "n_rules": len(ruleset.rules), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1, "texts_with_hit_by_label": by_label,
        "by_rule": by_rule,
    }


def evasion_recall(ruleset: RuleSet, adv_cfg: dict, seed: int, leet_map: dict | None = None) -> dict:
    validate_adversarial_config(adv_cfg)
    if not ruleset.rules:
        return _empty("configs/rules.yaml chưa có rule nào")
    carriers, neutral = adv_cfg["carriers"], adv_cfg["neutral_phrases"]
    skipped: list[str] = []
    usable = []
    for rule in ruleset.rules:  # bỏ rule mà bản gốc cũng không bắt được (vd bị whitelist chặn) để không đo sai
        phrase = " ".join(rule.tokens)
        if all(any(h.rule_id == rule.id for h in ruleset.match(c.format(w=phrase))) for c in carriers):
            usable.append((rule, phrase))
        else:
            skipped.append(rule.id)
    per_kind: dict[str, dict] = {}
    for kind in adv_cfg["kinds"]:
        n = det = 0
        misses: dict[str, int] = {}
        for rule, phrase in usable:
            # Biến đổi riêng cụm đích rồi mới nhúng vào câu dẫn; nếu biến đổi cả câu thì từ của câu dẫn trùng
            # với từ đích (vd "nay") cũng bị biến đổi và dính vào cụm đích, làm sai phép đo.
            mutated = perturb(phrase, kind, adv_cfg, seed, leet_map, only=set(rule.tokens))
            for c in carriers:
                variant = c.format(w=mutated)
                ok = any(h.rule_id == rule.id for h in ruleset.match(variant))
                n += 1
                det += ok
                if not ok:
                    misses[rule.id] = misses.get(rule.id, 0) + 1
        per_kind[kind] = {"in_scope": kind in adv_cfg["in_scope"], "n": n, "detected": det,
                          "recall": det / n if n else None, "rules_with_misses": misses}
    fp_by_kind: dict[str, dict] = {}
    for kind in adv_cfg["in_scope"]:  # câu sạch bị biến đổi toàn bộ mà vẫn không được dính rule nào
        n = fp = 0
        for phrase in neutral:
            for c in carriers:
                variant = perturb(c.format(w=phrase), kind, {**adv_cfg, "p_word": 1.0}, seed, leet_map)
                n += 1
                fp += bool(ruleset.match(variant))
        fp_by_kind[kind] = {"n": n, "false_positives": fp, "fp_rate": fp / n}
    return {"evaluated": True, "n_rules": len(ruleset.rules), "n_rules_measured": len(usable),
            "rules_skipped_baseline_missed": skipped, "per_kind": per_kind, "clean_false_positives": fp_by_kind}
