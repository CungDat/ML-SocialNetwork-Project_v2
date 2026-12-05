"""Scorer PhoBERT (slice 3.6): cùng giao diện với TfidfScorer. Chạy CPU, chỉ đọc trọng số ở máy (không tải).

Tiền xử lý đúng như lúc train: normalize_text (configs/data.yaml) rồi tách từ. torch/transformers chỉ cần khi
dùng scorer này (requirements-train.txt).
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import numpy as np

from src.data.preprocess import normalize_text

WEIGHTS = "model.safetensors"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class PhoBertScorer:
    def __init__(self, tokenizer, model, temperature: float, model_version: str, model_sha256: str,
                 preprocess_cfg: dict, segmenter: str, max_len: int):
        self._tokenizer, self._model = tokenizer, model
        self.temperature, self.model_version, self.model_sha256 = temperature, model_version, model_sha256
        self._preprocess_cfg, self._segmenter, self._max_len = dict(preprocess_cfg), segmenter, max_len
        self._lock = threading.Lock()  # một lượt suy luận mỗi lần: torch đã dùng nhiều luồng bên trong

    @classmethod
    def load(cls, model_dir: Path, calibration_path: Path, model_version: str, preprocess_cfg: dict,
             bounds: tuple[float, float], segmenter: str, max_len: int,
             expected_sha256_prefix: str | None) -> "PhoBertScorer":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(model_dir)
        sha = _sha256(model_dir / WEIGHTS)
        if expected_sha256_prefix and not sha.startswith(expected_sha256_prefix):
            raise ValueError(f"trọng số sai sha256 (cần bắt đầu bằng {expected_sha256_prefix})")
        t = float(json.loads(Path(calibration_path).read_text(encoding="utf-8"))["metrics"]["temperature"])
        if not bounds[0] <= t <= bounds[1]:
            raise ValueError(f"nhiệt độ {t} ngoài khoảng {bounds}")
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True).eval()
        return cls(tokenizer, model, t, model_version, sha, preprocess_cfg, segmenter, max_len)

    def score(self, text: str) -> float:
        import torch

        from src.moderation.train_phobert import segment_texts

        segmented = segment_texts([normalize_text(text, self._preprocess_cfg)], self._segmenter)
        batch = self._tokenizer(segmented, truncation=True, max_length=self._max_len, padding="max_length",
                                return_tensors="pt")
        with self._lock, torch.no_grad():
            logits = self._model(**batch).logits[0].double()
        z = float(logits[1] - logits[0]) / self.temperature
        return float(1.0 / (1.0 + np.exp(-z)))
