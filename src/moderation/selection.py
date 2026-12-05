"""Chọn ngưỡng theo tiêu chí precision khai báo trước (configs/quality.yaml: selection).

low  = ngưỡng nhỏ nhất đạt precision >= low_min_precision (bắt đầu hạ phân phối)
high = ngưỡng nhỏ nhất đạt precision >= high_min_precision (ẩn chờ duyệt)
Precision đo ở prevalence của tập chọn; ở prevalence thấp của nền tảng thật nó sẽ thấp hơn.
"""
from __future__ import annotations

import numpy as np


class SelectionError(ValueError):
    pass


def grid_from(cfg: dict) -> list[float]:
    n = int(round(1 / cfg["step"]))
    return [round(i * cfg["step"], 4) for i in range(1, n)]


def smallest_threshold(y: np.ndarray, p: np.ndarray, grid: list[float], min_precision: float) -> float:
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    for t in sorted(grid):
        flag = p >= t
        if flag.any() and y[flag].mean() >= min_precision - 1e-12:
            return float(t)
    raise SelectionError(f"không ngưỡng nào trong lưới đạt precision >= {min_precision}")


def select_band(y: np.ndarray, p: np.ndarray, cfg: dict, delta_high: float) -> dict:
    if not cfg["low_min_precision"] < cfg["high_min_precision"]:
        raise SelectionError("cần low_min_precision < high_min_precision")
    grid = grid_from(cfg)
    low = smallest_threshold(y, p, grid, cfg["low_min_precision"])
    high = smallest_threshold(y, p, grid, cfg["high_min_precision"])
    if not high + delta_high > low:
        raise SelectionError(f"khoảng quá hẹp: low={low}, high={high}, delta_high={delta_high}")
    return {"low": low, "high": high}
