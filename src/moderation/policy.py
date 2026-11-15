"""Nạp và kiểm tra tính nhất quán của configs/policy.yaml."""
from __future__ import annotations

from src.common.config import load_config

ZONES = ("low", "mid", "high")


def load_policy() -> dict:
    p = load_config("policy")
    validate_policy(p)
    return p


def validate_policy(p: dict) -> None:
    labels, actions = p["labels"], set(p["actions"])
    if set(p["ladder"]) != set(labels):
        raise ValueError("ladder phải có đúng các nhãn trong labels")
    for lab, zones in p["ladder"].items():
        if set(zones) != set(ZONES):
            raise ValueError(f"{lab}: cần đủ vùng {ZONES}")
        for z, act in zones.items():
            if act not in actions:
                raise ValueError(f"{lab}.{z}: hành động '{act}' không có trong actions")
    # Nhãn CLEAN không bao giờ được can thiệp
    if any(a != "ALLOW" for a in p["ladder"].get("CLEAN", {}).values()):
        raise ValueError("CLEAN phải luôn là ALLOW")
    # Mức can thiệp không giảm khi độ tin cậy tăng
    rank = {a: i for i, a in enumerate(p["actions"])}
    for lab, zones in p["ladder"].items():
        r = [rank[zones[z]] for z in ZONES]
        if r != sorted(r):
            raise ValueError(f"{lab}: hành động phải không giảm từ low -> high")
