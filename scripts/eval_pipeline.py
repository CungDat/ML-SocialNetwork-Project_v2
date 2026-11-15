"""Đánh giá pipeline đầy đủ trên ViHOS test (Slice 2.5): TF-IDF -> temperature scaling -> rule -> decision engine.

Chạy: python scripts/eval_pipeline.py
Cần: models/tfidf_vihos.joblib (train_tfidf) và results/calibration_tfidf_vihos.json (scripts/calibrate.py tfidf).
Ghi results/pipeline_vihos_test.json. Meta ghi `thresholds_status` lấy từ configs/thresholds.yaml: khi còn
`placeholder`, bảng so sánh gắn cảnh báo "ngưỡng chưa chọn trên gold".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.calibrate import TemperatureScaler, probs_to_logits  # noqa: E402
from src.moderation.decision import DecisionEngine  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.pipeline_eval import evaluate_pipeline  # noqa: E402
from src.moderation.rules import load_rules  # noqa: E402


def _temperature() -> float:
    cfg = load_config("calibration")
    path = ROOT / "results" / f"{cfg['models']['tfidf']['report_name']}.json"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Chạy trước: python scripts/calibrate.py tfidf")
    return float(json.loads(path.read_text(encoding="utf-8"))["metrics"]["temperature"])


def main() -> None:
    setup_utf8()
    import joblib

    model_path = ROOT / load_config("tfidf")["output"]["model_path"]
    if not model_path.exists():
        raise FileNotFoundError(f"Chưa có {model_path}. Chạy trước: python -m src.moderation.train_tfidf")
    model = joblib.load(model_path)
    cal = load_config("calibration")
    scaler = TemperatureScaler(tuple(cal["temperature"]["bounds"]))
    scaler.temperature = _temperature()

    test = build_vihos_splits()[0]["test"]
    raw = model.predict_proba_toxic(pd.Series(test["text"]))
    p = scaler.transform(probs_to_logits(raw, cal["logit_eps"]))

    engine = DecisionEngine.from_config()
    ruleset = load_rules()
    metrics = evaluate_pipeline(engine, ruleset, p, test["text"].tolist(), test["label"].to_numpy(),
                                thresholds_status=engine.thresholds["status"], model_version="tfidf_char_word_lr")
    out = write_report(
        "pipeline_vihos_test", metrics,
        meta={"dataset": "vihos", "split": "test", "synthetic": False, "model": "tfidf+calibration+decision",
              "thresholds_status": engine.thresholds["status"], "n_rules": len(ruleset.rules),
              "temperature": scaler.temperature},
    )
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
