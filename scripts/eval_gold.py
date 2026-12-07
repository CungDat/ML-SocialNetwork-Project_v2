"""Đánh giá mô hình đang dùng, tầng rule và pipeline trên test vàng. Chạy sau scripts/split_gold.py.

python scripts/eval_gold.py --split dev              # lặp lại được, dùng để chọn ngưỡng
python scripts/eval_gold.py --split test --final     # đánh giá cuối: chạm gold_test càng ít càng tốt
TF-IDF ghi tfidf_gold_<split> và pipeline_gold_<split>; PhoBERT ghi phobert_gold_<split> và pipeline_phobert_gold_<split>
(không đè kết quả của nhau); rules_gold_<split> chung. scripts/compare.py tự nhặt.
python scripts/eval_gold.py --split dev --model phobert   # chỉ trên dev: ghi phobert_gold_dev và pipeline_phobert_gold_dev,
không đổi mô hình của service (cần trọng số ở models/phobert_vihos).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.preprocess import normalize_text  # noqa: E402
from src.moderation.decision import DecisionEngine  # noqa: E402
from src.moderation.evaluate import classification_metrics, write_report  # noqa: E402
from src.moderation.pipeline_eval import evaluate_pipeline  # noqa: E402
from src.moderation.rule_eval import evaluate_rules  # noqa: E402
from src.moderation.rules import load_rules  # noqa: E402
from src.moderation.train_tfidf import LABELS, NAMES  # noqa: E402
from services.moderation.factory import load_scorer  # noqa: E402


def gold_path(split: str) -> Path:
    return ROOT / load_config("gold")["paths"][split]


def active_kind() -> str:
    return load_config("service")["scorer"]["kind"]


def load_active_scorer(kind: str | None = None):
    cfg = load_config("service")
    if kind:  # chỉ cho lần đánh giá này, không ghi vào cấu hình
        cfg = {**cfg, "scorer": {**cfg["scorer"], "kind": kind}}
    scorer = load_scorer(cfg)
    if scorer is None:
        raise ValueError("không nạp được mô hình đang dùng; chạy: python tasks.py results")
    return scorer


def load_gold(path: Path) -> tuple[list[str], np.ndarray]:
    """Văn bản đã làm sạch như dữ liệu train + nhãn nhị phân."""
    cfg = load_config("gold")
    if not Path(path).exists():
        raise ValueError(f"chưa có {path}: cần gán nhãn rồi chạy scripts/split_gold.py")
    df = pd.read_csv(path, encoding="utf-8", dtype=str, keep_default_na=False)
    text = cfg["columns"]["text"]
    if text not in df.columns or "label" not in df.columns or not len(df):
        raise ValueError(f"{path} thiếu cột {text}/label hoặc rỗng")
    unknown = sorted(set(df["label"]) - set(cfg["labels"]))
    if unknown:
        raise ValueError(f"{path}: nhãn lạ {unknown}")
    pre = load_config("data")["preprocess"]
    return [normalize_text(t, pre) for t in df[text]], df["label"].isin(cfg["toxic_labels"]).to_numpy().astype(int)


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--final", action="store_true", help="bắt buộc với --split test")
    p.add_argument("--model", choices=["phobert"], help="đánh giá PhoBERT thay vì mô hình đang dùng (chỉ dev)")
    a = p.parse_args(argv)
    if a.split == "test" and a.model:
        print("--model chỉ dùng với --split dev: gold_test dành cho mô hình đã chọn.", file=sys.stderr)
        return 2
    if a.split == "test" and not a.final:
        print("gold_test chỉ dùng để đánh giá cuối: thêm --final nếu đã chọn xong ngưỡng và mô hình.", file=sys.stderr)
        return 2
    try:
        texts, y = load_gold(gold_path(a.split))
        scorer = load_active_scorer(a.model) if a.model else load_active_scorer()
        probs = np.array([scorer.score(t) for t in texts])
        engine = DecisionEngine.from_config()
        ruleset = load_rules(engine.policy)
        meta = {"dataset": "gold", "split": a.split, "synthetic": False, "model_version": scorer.model_version,
                "thresholds_status": engine.thresholds["status"]}
        if a.model:
            write_report(f"{a.model}_gold_{a.split}",
                         classification_metrics(y, (probs >= 0.5).astype(int), LABELS, NAMES, probs=probs),
                         meta={**meta, "model": a.model, "thresholds_status": None})
            write_report(f"pipeline_{a.model}_gold_{a.split}",
                         evaluate_pipeline(engine, ruleset, probs, texts, y,
                                           thresholds_status=engine.thresholds["status"],
                                           model_version=scorer.model_version),
                         meta={**meta, "model": f"{a.model}+calibration+decision", "n_rules": len(ruleset.rules)})
            print(f"Đã ghi kết quả {a.model} trên gold_{a.split}.")
            return 0
        kind = active_kind()  # tên file theo mô hình thật đang chấm
        write_report(f"{kind}_gold_{a.split}",
                     classification_metrics(y, (probs >= 0.5).astype(int), LABELS, NAMES, probs=probs),
                     meta={**meta, "model": scorer.model_version, "thresholds_status": None})
        write_report(f"rules_gold_{a.split}", evaluate_rules(ruleset, texts, y), meta={**meta, "model": "rules"})
        write_report(f"pipeline_phobert_gold_{a.split}" if kind == "phobert" else f"pipeline_gold_{a.split}",
                     evaluate_pipeline(engine, ruleset, probs, texts, y, thresholds_status=engine.thresholds["status"],
                                       model_version=scorer.model_version),
                     meta={**meta, "model": f"{kind}+calibration+decision", "n_rules": len(ruleset.rules)})
    except ValueError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    print(f"Đã ghi kết quả gold_{a.split}. Chạy python scripts/compare.py để cập nhật bảng so sánh.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
