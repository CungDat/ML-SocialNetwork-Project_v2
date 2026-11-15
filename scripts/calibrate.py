"""Hiệu chỉnh xác suất bằng temperature scaling, fit trên val, đánh giá trên test (Slice 2.2).

Chạy:
  python scripts/calibrate.py tfidf     # cần models/tfidf_vihos.joblib (python -m src.moderation.train_tfidf)
  python scripts/calibrate.py phobert   # cần <checkpoint_dir>/logits.npz (train_phobert tạo sau khi train đầy đủ)
Ghi results/calibration_<model>_vihos.json qua write_report (synthetic=False).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.moderation.calibrate import calibration_metrics, probs_to_logits  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402


def _tfidf_logits(eps: float):
    import joblib

    from src.data.load_vihos import build_vihos_splits
    from src.moderation.train_tfidf import TfidfLR  # noqa: F401  (cần để giải nén joblib)

    path = ROOT / load_config("tfidf")["output"]["model_path"]
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Chạy trước: python -m src.moderation.train_tfidf")
    model = joblib.load(path)
    splits, _ = build_vihos_splits()
    val, test = splits["val"], splits["test"]
    return (probs_to_logits(model.predict_proba_toxic(val["text"]), eps), val["label"].to_numpy(),
            probs_to_logits(model.predict_proba_toxic(test["text"]), eps), test["label"].to_numpy())


def _phobert_logits(file_name: str):
    path = ROOT / load_config("phobert")["output"]["checkpoint_dir"] / file_name
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Train PhoBERT đầy đủ trước (Colab T4).")
    z = np.load(path)
    return z["val_logits"], z["val_labels"], z["test_logits"], z["test_labels"]


def main() -> None:
    setup_utf8()
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["tfidf", "phobert"])
    args = parser.parse_args()
    cfg = load_config("calibration")
    if args.model == "tfidf":
        arrays = _tfidf_logits(cfg["logit_eps"])
    else:
        arrays = _phobert_logits(cfg["models"]["phobert"]["logits_file"])
    metrics = calibration_metrics(*arrays, bounds=tuple(cfg["temperature"]["bounds"]),
                                  n_bins=cfg["reliability"]["n_bins"])
    out = write_report(
        cfg["models"][args.model]["report_name"],
        metrics,
        meta={"dataset": cfg["dataset"], "split": "fit=val, eval=test", "synthetic": False,
              "model": args.model, "method": "temperature_scaling"},
    )
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
