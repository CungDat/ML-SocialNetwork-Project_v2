"""Nạp và kiểm tra tính nhất quán của configs/policy.yaml và configs/thresholds.yaml."""
from __future__ import annotations

from src.common.config import load_config

ZONES = ("low", "mid", "high")
REQUIRED = ("labels", "actions", "ladder", "strikes", "decision")
THRESHOLD_STATUSES = ("placeholder", "chosen_on_val", "chosen_on_gold")
DECISION_KEYS =("model_output", "gate", "default_toxic_label", "rule_labels")
STRIKE_KEYS = ("warn_at", "restrict_posting_at", "temp_ban_at")


def load_policy() -> dict:
    p = load_config("policy")
    validate_policy(p)
    return p


def load_thresholds(policy: dict | None = None) -> dict:
    th = load_config("thresholds")
    validate_thresholds(th, policy or load_policy())
    return th


def validate_policy(p: dict) -> None:
    missing = [k for k in REQUIRED if k not in p]
    if missing:
        raise ValueError(f"policy thiếu mục bắt buộc: {missing}")
    labels, actions = p["labels"], set(p["actions"])
    neutral = p.get("neutral_label", "CLEAN")
    if neutral not in labels:
        raise ValueError(f"neutral_label {neutral!r} không nằm trong labels")
    if set(p["ladder"]) != set(labels):
        raise ValueError("ladder phải có đúng các nhãn trong labels")
    for lab, zones in p["ladder"].items():
        if set(zones) != set(ZONES):
            raise ValueError(f"{lab}: cần đủ vùng {ZONES}")
        for z, act in zones.items():
            if act not in actions:
                raise ValueError(f"{lab}.{z}: hành động '{act}' không có trong actions")
    # Nhãn trung tính không bao giờ được can thiệp
    if any(a != "ALLOW" for a in p["ladder"][neutral].values()):
        raise ValueError(f"{neutral} (nhãn trung tính) phải luôn là ALLOW")
    rank = {a: i for i, a in enumerate(p["actions"])}
    # Mức can thiệp không giảm khi độ tin cậy tăng
    for lab, zones in p["ladder"].items():
        r = [rank[zones[z]] for z in ZONES]
        if r != sorted(r):
            raise ValueError(f"{lab}: hành động phải không giảm từ low -> high")
    # labels sắp theo mức nghiêm trọng tăng dần: ở cùng vùng, nhãn nặng hơn không được nhẹ hơn
    for z in ZONES:
        r = [rank[p["ladder"][lab][z]] for lab in labels]
        if r != sorted(r):
            raise ValueError(
                f"Vùng {z}: nhãn nặng hơn không được có hành động nhẹ hơn nhãn nhẹ hơn "
                f"(labels phải sắp theo mức nghiêm trọng tăng dần)"
            )
    _validate_decision(p["decision"], labels, neutral)
    s = p["strikes"]
    if any(k not in s for k in STRIKE_KEYS) or "expire_days" not in s:
        raise ValueError(f"strikes cần đủ {STRIKE_KEYS} và expire_days")
    if not (0 < s["warn_at"] < s["restrict_posting_at"] < s["temp_ban_at"]):
        raise ValueError("strikes phải tăng dần: 0 < warn_at < restrict_posting_at < temp_ban_at")
    if s["expire_days"] <= 0:
        raise ValueError("strikes.expire_days phải > 0")


def _validate_decision(d: dict, labels: list, neutral: str) -> None:
    """Mô hình nhị phân + rule: nhãn độc hại mặc định và nhãn chỉ rule được gán phải hợp lệ."""
    missing = [k for k in DECISION_KEYS if k not in d]
    if missing:
        raise ValueError(f"decision thiếu: {missing}")
    if d["model_output"] != "binary_toxic" or d["gate"] != "p_toxic":
        raise ValueError("decision hiện chỉ hỗ trợ model_output=binary_toxic và gate=p_toxic")
    toxic_labels = [lab for lab in labels if lab != neutral]
    if d["default_toxic_label"] not in toxic_labels:
        raise ValueError(f"default_toxic_label phải là một nhãn độc hại: {toxic_labels}")
    bad = [lab for lab in d["rule_labels"] if lab not in toxic_labels]
    if bad or not d["rule_labels"]:
        raise ValueError(f"rule_labels phải là tập con không rỗng của {toxic_labels}, nhận {d['rule_labels']}")
    if d["default_toxic_label"] in d["rule_labels"]:
        raise ValueError("default_toxic_label không được nằm trong rule_labels (nhãn mặc định không cần rule)")


def validate_thresholds(th: dict, policy: dict) -> None:
    """Ngưỡng low < high trong (0, 1]; nhãn có ngưỡng riêng phải có trong policy (trừ nhãn trung tính)."""
    neutral = policy.get("neutral_label", "CLEAN")

    def check(name: str, v: dict) -> None:
        if not (0 < v["low"] < v["high"] <= 1):
            raise ValueError(f"{name}: cần 0 < low < high <= 1, nhận {v}")

    if th.get("status") not in THRESHOLD_STATUSES:
        raise ValueError(f"thresholds.status phải là một trong {THRESHOLD_STATUSES}, nhận {th.get('status')!r}")
    if "default" not in th:
        raise ValueError("thresholds thiếu mục default")
    check("default", th["default"])
    delta = th.get("tightened_for_new_accounts", {}).get("delta_high", 0.0)
    if delta > 0:
        raise ValueError("tightened_for_new_accounts.delta_high phải <= 0 (tài khoản mới chỉ được siết, không nới)")
    if th["default"]["high"] + delta <= th["default"]["low"]:
        raise ValueError("default: delta_high của tài khoản mới làm high <= low")
    for lab, v in th.get("per_label", {}).items():
        if lab not in policy["labels"] or lab == neutral:
            raise ValueError(f"per_label.{lab}: không phải nhãn cần ngưỡng trong policy")
        check(lab, v)
        delta = th.get("tightened_for_new_accounts", {}).get("delta_high", 0.0)
        if v["high"] + delta <= v["low"]:
            raise ValueError(f"{lab}: delta_high của tài khoản mới làm high <= low")
