"""Bằng chứng cho từ điển rule: mỗi rule khớp bao nhiêu câu độc hại/sạch (theo nhãn NGƯỜI GÁN) trên ViHOS train và val.

Chạy: python scripts/rule_evidence.py
Chủ ý KHÔNG đụng tập test: test chỉ dùng một lần cho đánh giá cuối (scripts/eval_adversarial.py).
Ghi results/rule_evidence_vihos.json qua write_report. Rule rỗng thì không ghi gì.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.rule_eval import evaluate_rules  # noqa: E402
from src.moderation.rules import load_rules  # noqa: E402


def main() -> None:
    setup_utf8()
    rules = load_rules()
    if not rules.rules:
        print("Skip: configs/rules.yaml has no rules.")
        return
    splits, _ = build_vihos_splits()
    metrics = {}
    for name in ("train", "val"):
        df = splits[name]
        ev = evaluate_rules(rules, df["text"].tolist(), df["label"].to_numpy())
        metrics[name] = {"n": ev["n"], "by_rule": {r.id: ev["by_rule"].get(r.id, {"hits": 0, "on_toxic": 0, "on_clean": 0})
                                                   for r in rules.rules},
                         "precision_any_rule": ev["precision"], "recall_any_rule": ev["recall"]}
    out = write_report("rule_evidence_vihos", metrics,
                       meta={"dataset": "vihos", "split": "train+val (test untouched)", "synthetic": False,
                             "model": "rules", "purpose": "lexicon_selection_evidence"})
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
