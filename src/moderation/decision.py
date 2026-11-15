"""Decision engine (Slice 2.3): P(độc hại) đã hiệu chỉnh + rule hit + ngữ cảnh tài khoản -> hành động.

Thuật toán (docs/specs/sprint2_decision_engine.md mục 2):
1. Nhãn: có rule hit -> nhãn nặng nhất trong các hit (labels sắp theo mức nghiêm trọng tăng dần).
   Không có hit -> default_toxic_label nếu p_toxic >= ngưỡng low của nhãn đó, ngược lại nhãn trung tính.
2. Vùng theo ngưỡng của nhãn (per_label, không có thì default): p < low -> low; low <= p < high -> mid;
   p >= high -> high. Tài khoản mới: high += delta_high (<= 0).
3. Hành động = ladder[nhãn][vùng]. Nhãn trung tính luôn ALLOW (policy đã validate).
Hàm thuần, không đọc file, không ngẫu nhiên: cùng đầu vào cho cùng quyết định và cùng trace.
p_toxic thiếu/NaN/ngoài [0,1] bị từ chối (ValueError) chứ không đoán; fallback rule-only khi mô hình
không khả dụng thuộc Sprint 3 (circuit breaker).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import numbers
from dataclasses import dataclass
from typing import Iterable

from src.moderation.policy import load_policy, load_thresholds, validate_policy, validate_thresholds
from src.moderation.rules import RuleHit, RuleSet, top_label

ZONES = ("low", "mid", "high")


@dataclass(frozen=True)
class Decision:
    action: str
    label: str
    zone: str
    p_toxic: float
    thresholds_used: dict
    rule_hits: tuple
    trace: dict

    def to_dict(self) -> dict:
        return {
            "action": self.action, "label": self.label, "zone": self.zone, "p_toxic": self.p_toxic,
            "thresholds_used": dict(self.thresholds_used), "rule_hits": [dict(h) for h in self.rule_hits],
            "trace": json.loads(json.dumps(self.trace)),
        }


def _zone(p: float, low: float, high: float) -> str:
    return "low" if p < low else ("mid" if p < high else "high")


def _check_probability(p: object) -> float:
    if isinstance(p, bool) or not isinstance(p, numbers.Real):
        raise ValueError(f"p_toxic phải là số trong [0, 1], nhận {p!r}")
    p = float(p)
    if not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError(f"p_toxic phải hữu hạn và nằm trong [0, 1], nhận {p!r}")
    return p


class DecisionEngine:
    def __init__(self, policy: dict, thresholds: dict):
        validate_policy(policy)
        validate_thresholds(thresholds, policy)
        # Bản sao: sửa dict gốc sau khi dựng engine không được làm đổi quyết định
        self.policy, self.thresholds = copy.deepcopy(policy), copy.deepcopy(thresholds)
        policy, thresholds = self.policy, self.thresholds
        self.neutral: str = policy.get("neutral_label", "CLEAN")
        self.labels: list[str] = list(policy["labels"])
        self.default_toxic: str = policy["decision"]["default_toxic_label"]
        self.delta_high: float = thresholds.get("tightened_for_new_accounts", {}).get("delta_high", 0.0)
        self.config_hash = hashlib.sha256(
            json.dumps({"policy": policy, "thresholds": thresholds}, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()

    @classmethod
    def from_config(cls) -> "DecisionEngine":
        policy = load_policy()
        return cls(policy, load_thresholds(policy))

    def _band(self, label: str, is_new_account: bool) -> tuple[float, float]:
        t = self.thresholds.get("per_label", {}).get(label, self.thresholds["default"])
        high = t["high"] + (self.delta_high if is_new_account else 0.0)
        return float(t["low"]), float(high)

    def decide(
        self,
        p_toxic: float,
        rule_hits: Iterable[RuleHit] = (),
        is_new_account: bool = False,
        model_version: str | None = None,
    ) -> Decision:
        p = _check_probability(p_toxic)
        hits = tuple(rule_hits)
        allowed = [lab for lab in self.labels if lab != self.neutral]
        for h in hits:
            if h.label not in allowed:
                raise ValueError(f"rule hit {h.rule_id}: nhãn {h.label!r} không hợp lệ, cần một trong {allowed}")

        if hits:
            label, source = top_label(list(hits), self.labels), "rule"
        else:
            low, _ = self._band(self.default_toxic, is_new_account)
            label, source = (self.default_toxic, "model") if p >= low else (self.neutral, "model")

        if label == self.neutral:
            low, high = self._band(self.default_toxic, is_new_account)
            zone = "low"  # p < low của nhãn độc hại mặc định; ladder của nhãn trung tính là ALLOW ở mọi vùng
        else:
            low, high = self._band(label, is_new_account)
            zone = _zone(p, low, high)
        action = self.policy["ladder"][label][zone]

        hit_dicts = tuple(
            {"rule_id": h.rule_id, "label": h.label, "matched_text": h.matched_text, "view": h.view}
            for h in hits
        )
        trace = {
            "label_source": source,
            "model_version": model_version,
            "config_hash": self.config_hash,
            "rule_ids": sorted({h.rule_id for h in hits}),
            "is_new_account": bool(is_new_account),
            "ladder_cell": f"{label}.{zone}",
        }
        return Decision(
            action=action, label=label, zone=zone, p_toxic=p,
            thresholds_used={"low": low, "high": high, "new_account_adjusted": bool(is_new_account)},
            rule_hits=hit_dicts, trace=trace,
        )

    def decide_text(
        self,
        text: object,
        p_toxic: float,
        ruleset: RuleSet,
        is_new_account: bool = False,
        model_version: str | None = None,
    ) -> Decision:
        return self.decide(p_toxic, ruleset.match(text), is_new_account, model_version)
