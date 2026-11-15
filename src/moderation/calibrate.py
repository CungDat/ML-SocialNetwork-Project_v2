"""Hiệu chỉnh xác suất nhị phân bằng temperature scaling (Slice 2.2).

p_calibrated = sigmoid(logit / T), T > 0 là một tham số duy nhất fit trên tập VAL bằng cực tiểu NLL.
- Đơn điệu theo logit nên KHÔNG đổi thứ tự xếp hạng (PR-AUC giữ nguyên) và không đổi dấu của logit
  (T > 0), tức nhãn dự đoán ở ngưỡng 0,5 không đổi.
- Không fit trên test hay gold; test chỉ để đánh giá trước/sau.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def probs_to_logits(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """P(độc hại) -> logit, cắt vào [eps, 1-eps] để tránh vô cực."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def nll(logits: np.ndarray, y: np.ndarray) -> float:
    """Binary cross-entropy trung bình, ổn định số học (không tràn với logit lớn)."""
    z = np.asarray(logits, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.mean(np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z)))))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def _check_binary(logits: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z, y = np.asarray(logits, dtype=float), np.asarray(y).astype(int)
    if z.ndim != 1 or len(z) != len(y):
        raise ValueError("logits và y phải là mảng 1 chiều cùng độ dài")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits có giá trị không hữu hạn (NaN/inf)")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y chỉ được gồm 0 và 1")
    return z, y


class TemperatureScaler:
    def __init__(self, bounds: tuple[float, float] = (0.05, 20.0)):
        lo, hi = bounds
        if not (0 < lo < hi):
            raise ValueError("bounds phải thỏa 0 < lo < hi")
        self.bounds = (float(lo), float(hi))
        self.temperature = 1.0
        self.at_bound = False
        self.fitted = False

    def fit(self, logits: np.ndarray, y: np.ndarray) -> "TemperatureScaler":
        z, y = _check_binary(logits, y)
        if len(np.unique(y)) < 2:
            raise ValueError("Cần cả hai lớp trong tập fit để hiệu chỉnh")
        lo, hi = np.log(self.bounds[0]), np.log(self.bounds[1])
        res = minimize_scalar(lambda lt: nll(z / np.exp(lt), y), bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-8})
        self.temperature = float(np.exp(res.x))
        tol = 1e-3 * (hi - lo)
        self.at_bound = bool(res.x <= lo + tol or res.x >= hi - tol)
        self.fitted = True
        return self

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        return np.asarray(logits, dtype=float) / self.temperature

    def transform(self, logits: np.ndarray) -> np.ndarray:
        """Logit thô -> P(độc hại) đã hiệu chỉnh."""
        return sigmoid(self.transform_logits(logits))

    def to_dict(self) -> dict:
        return {"temperature": self.temperature, "bounds": list(self.bounds), "at_bound": self.at_bound}


def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Biểu đồ độ tin cậy cho lớp dương: chia theo P(độc hại), mỗi bin có số mẫu, p trung bình, tần suất thật."""
    p, y = np.asarray(p, dtype=float), np.asarray(y).astype(int)
    if n_bins < 1:
        raise ValueError("n_bins phải >= 1")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        bins.append({
            "bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]), "n": n,
            "mean_p": float(p[m].mean()) if n else None,
            "frac_positive": float(y[m].mean()) if n else None,
        })
    return bins


def _split_metrics(z_raw: np.ndarray, z_cal: np.ndarray, y: np.ndarray, n_bins: int) -> dict:
    from sklearn.metrics import average_precision_score

    from src.moderation.evaluate import expected_calibration_error

    out = {}
    for tag, z in (("before", z_raw), ("after", z_cal)):
        p = sigmoid(z)
        out[tag] = {
            "nll": nll(z, y),
            "brier": brier(p, y),
            "ece_positive_class": ece_positive_class(p, y, n_bins),
            "ece_max_confidence": expected_calibration_error(p, y),
            "accuracy_at_0.5": float(np.mean((p >= 0.5).astype(int) == y)),
            "pr_auc": float(average_precision_score(y, p)),
        }
    return out


def calibration_metrics(val_logits, val_y, test_logits, test_y, bounds=(0.05, 20.0), n_bins: int = 10) -> dict:
    """Fit T trên val; báo cáo trước/sau trên val (đã fit) và test (đánh giá thật)."""
    vz, vy = _check_binary(val_logits, val_y)
    tz, ty = _check_binary(test_logits, test_y)
    scaler = TemperatureScaler(bounds).fit(vz, vy)
    t_cal = scaler.transform_logits(tz)
    return {
        **scaler.to_dict(),
        "n_val": int(len(vz)),
        "n_test": int(len(tz)),
        "val_fit": _split_metrics(vz, scaler.transform_logits(vz), vy, n_bins),
        "test_eval": _split_metrics(tz, t_cal, ty, n_bins),
        "reliability_test_before": reliability_bins(sigmoid(tz), ty, n_bins),
        "reliability_test_after": reliability_bins(sigmoid(t_cal), ty, n_bins),
    }


def ece_positive_class(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """ECE theo P(độc hại) (khác evaluate.expected_calibration_error dùng độ tin cậy của lớp dự đoán)."""
    bins = reliability_bins(p, y, n_bins)
    total = sum(b["n"] for b in bins)
    if total == 0:
        return 0.0
    return float(sum(b["n"] / total * abs(b["frac_positive"] - b["mean_p"]) for b in bins if b["n"]))
