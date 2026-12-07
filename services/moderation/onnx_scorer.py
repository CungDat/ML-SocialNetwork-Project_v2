"""Scorer PhoBERT chạy bằng ONNX Runtime: cùng giao diện với TfidfScorer và PhoBertScorer.

Chỉ import onnxruntime và transformers khi gọi load(); không cần torch lúc suy luận.
Pad theo độ dài thật (padding=True) cho từng câu, cắt tối đa theo max_len của lúc train.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from src.data.preprocess import normalize_text
from services.moderation.phobert_scorer import _sha256


class OnnxPhoBertScorer:
    def __init__(self, tokenizer, session, temperature: float, model_version: str, model_sha256: str,
                 preprocess_cfg: dict, segmenter: str, max_len: int):
        self._tokenizer, self._session = tokenizer, session
        self._input_names = tuple(inp.name for inp in session.get_inputs())
        self.temperature, self.model_version, self.model_sha256 = temperature, model_version, model_sha256
        self._preprocess_cfg, self._segmenter, self._max_len = dict(preprocess_cfg), segmenter, max_len
        self._lock = threading.Lock()  # một lượt suy luận mỗi lần: onnxruntime đã dùng nhiều luồng bên trong

    @classmethod
    def load(cls, model_path: Path, tokenizer_dir: Path, calibration_path: Path, model_version: str,
             preprocess_cfg: dict, bounds: tuple[float, float], segmenter: str, max_len: int,
             expected_sha256_prefix: str | None) -> "OnnxPhoBertScorer":
        model_path, tokenizer_dir = Path(model_path), Path(tokenizer_dir)
        sha = _sha256(model_path)
        if expected_sha256_prefix and not sha.startswith(expected_sha256_prefix):
            raise ValueError(f"trọng số ONNX sai sha256 (cần bắt đầu bằng {expected_sha256_prefix})")
        t = float(json.loads(Path(calibration_path).read_text(encoding="utf-8"))["metrics"]["temperature"])
        if not bounds[0] <= t <= bounds[1]:
            raise ValueError(f"nhiệt độ {t} ngoài khoảng {bounds}")

        import onnxruntime as ort
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        return cls(tokenizer, session, t, model_version, sha, preprocess_cfg, segmenter, max_len)

    def score(self, text: str) -> float:
        from src.moderation.train_phobert import segment_texts

        segmented = segment_texts([normalize_text(text, self._preprocess_cfg)], self._segmenter)
        batch = self._tokenizer(segmented, truncation=True, max_length=self._max_len, padding=True,
                                return_tensors="np")
        feed = {k: np.asarray(batch[k], dtype=np.int64) for k in self._input_names if k in batch}
        with self._lock:
            logits = np.asarray(self._session.run(None, feed)[0][0], dtype=np.float64)
        z = float(logits[1] - logits[0]) / self.temperature
        return float(1.0 / (1.0 + np.exp(-z)))
