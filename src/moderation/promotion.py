"""So sánh ứng viên với bản đang dùng và cổng chất lượng trước promote (Slice 4.3).

Cổng đo trên gold_dev nếu có, chưa có thì ViHOS val. KHÔNG dùng test để quyết định.
Scorer nào cũng được, miễn có score(text) -> P(độc hại) đã hiệu chỉnh.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_config
from src.moderation.decision import DecisionEngine
from src.moderation.evaluate import classification_metrics
from src.moderation.rules import RuleSet
from src.moderation.train_tfidf import LABELS, NAMES


class PromotionError(RuntimeError):
    pass


def gate_dataset(splits: dict, gold_dev: Path, manifest: dict) -> tuple[str, list[str], list[int]]:
    """(tên, văn bản, nhãn nhị phân). Gold có mà hỏng thì báo lỗi, không lặng lẽ quay về val."""
    gold_dev = Path(gold_dev)
    if not gold_dev.exists():
        val = splits["val"]
        return "val", val["text"].tolist(), [int(y) for y in val["label"]]
    cfg = load_config("gold")
    df = pd.read_csv(gold_dev, encoding="utf-8", dtype=str, keep_default_na=False)
    text_col = cfg["columns"]["text"]
    if text_col not in df.columns or "label" not in df.columns or not len(df):
        raise PromotionError(f"{gold_dev.name} thiếu cột {text_col}/label hoặc rỗng")
    unknown = set(df["label"]) - set(cfg["labels"])
    if unknown:
        raise PromotionError(f"{gold_dev.name} có nhãn lạ: {sorted(unknown)}")
    trained_with_feedback = manifest.get("data", {}).get("n_feedback_added", 0) > 0
    if trained_with_feedback and gold_dev.name not in manifest.get("summary", {}).get("excluded_eval_sources", []):
        raise PromotionError(f"ứng viên được train khi chưa có {gold_dev.name}, phản hồi có thể chứa câu gold; "
                             "chạy retrain lại")
    return "gold_dev", df[text_col].tolist(), [int(lab in cfg["toxic_labels"]) for lab in df["label"]]


def compare(active, candidate, texts: list[str], labels: list[int], engine: DecisionEngine, ruleset: RuleSet,
            feedback_texts: list[str]) -> dict:
    def probabilities(scorer, items):
        return np.array([scorer.score(t) for t in items], dtype=float)

    def changed(items, pa, pc) -> int:
        n = 0
        for text, a, c in zip(items, pa, pc):
            hits = ruleset.match(text)
            n += engine.decide(float(a), hits).action != engine.decide(float(c), hits).action
        return int(n)

    pa, pc = probabilities(active, texts), probabilities(candidate, texts)
    y = np.asarray(labels)
    scored = {name: classification_metrics(y, (p >= 0.5).astype(int), LABELS, NAMES, probs=p)
              for name, p in (("active", pa), ("candidate", pc))}
    fa, fc = probabilities(active, feedback_texts), probabilities(candidate, feedback_texts)
    return {
        "gate_set": {"n": len(texts), **scored,
                     "macro_f1_delta": scored["candidate"]["macro_f1"] - scored["active"]["macro_f1"],
                     "decisions_changed": changed(texts, pa, pc)},
        "feedback_texts": {"n": len(feedback_texts), "decisions_changed": changed(feedback_texts, fa, fc)},
    }


def gate(report: dict, max_drop: float) -> tuple[bool, str]:
    delta = report["gate_set"]["macro_f1_delta"]
    passed = delta >= -max_drop - 1e-12
    verdict = "đạt" if passed else "TRƯỢT"
    return passed, f"cổng {verdict}: macro-F1 thay đổi {delta:+.4f}, cho phép giảm tối đa {max_drop}"
