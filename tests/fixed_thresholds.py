"""Bảng ngưỡng cố định cho test hành vi. configs/thresholds.yaml đổi khi chọn ngưỡng; test hành vi không đổi theo."""
FIXED = {
    "status": "placeholder",
    "default": {"low": 0.5, "high": 0.9},
    "per_label": {"OFFENSIVE": {"low": 0.5, "high": 0.9}, "HATE": {"low": 0.4, "high": 0.95}},
    "tightened_for_new_accounts": {"delta_high": -0.05},
}
