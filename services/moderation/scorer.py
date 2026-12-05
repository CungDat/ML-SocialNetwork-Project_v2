"""Scorer: văn bản gốc -> P(độc hại) đã hiệu chỉnh.

Giao diện service cần: thuộc tính model_version, model_sha256, temperature và hàm score(text) -> float.
Tiền xử lý phải đúng như lúc train (configs/data.yaml: preprocess).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import joblib
import pandas as pd

from src.data.preprocess import normalize_text
from src.moderation.calibrate import TemperatureScaler, probs_to_logits


def _read_temperature(path: Path, bounds: tuple[float, float]) -> float:
    try:
        t = float(json.loads(path.read_text(encoding="utf-8"))["metrics"]["temperature"])
    except (KeyError, TypeError, json.JSONDecodeError) as e:
        raise ValueError(f"File hiệu chỉnh không đọc được nhiệt độ: {path}") from e
    if not bounds[0] <= t <= bounds[1]:
        raise ValueError(f"Nhiệt độ {t} ngoài khoảng {bounds}: {path}")
    return t


class TfidfScorer:
    def __init__(self, model, scaler: TemperatureScaler, model_version: str, model_sha256: str,
                 preprocess_cfg: dict, logit_eps: float):
        self._model, self._scaler = model, scaler
        self._preprocess_cfg, self._eps = dict(preprocess_cfg), logit_eps
        self.model_version, self.model_sha256 = model_version, model_sha256
        self.temperature = scaler.temperature

    @classmethod
    def load(cls, model_path: Path, calibration_path: Path, model_version: str, preprocess_cfg: dict,
             bounds: tuple[float, float], logit_eps: float) -> "TfidfScorer":
        """joblib là pickle: chỉ gọi với đường dẫn lấy từ cấu hình của dự án."""
        scaler = TemperatureScaler(bounds)
        scaler.temperature = _read_temperature(Path(calibration_path), bounds)
        data = Path(model_path).read_bytes()  # băm đúng những byte được nạp
        model = joblib.load(io.BytesIO(data))
        return cls(model, scaler, model_version, hashlib.sha256(data).hexdigest(), preprocess_cfg, logit_eps)

    def score_many(self, texts) -> "np.ndarray":
        """Chấm cả loạt (dùng cho đánh giá offline), cùng tiền xử lý và hiệu chỉnh như score."""
        cleaned = pd.Series([normalize_text(t, self._preprocess_cfg) for t in texts])
        raw = self._model.predict_proba_toxic(cleaned)
        return self._scaler.transform(probs_to_logits(raw, self._eps))

    def score(self, text: str) -> float:
        cleaned = normalize_text(text, self._preprocess_cfg)
        raw = self._model.predict_proba_toxic(pd.Series([cleaned]))
        return float(self._scaler.transform(probs_to_logits(raw, self._eps))[0])
