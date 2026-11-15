"""Bộ adversarial bán tự động (Slice 2.4): độ bền của mô hình và đo tầng rule.

Chạy: python scripts/eval_adversarial.py
- Mô hình (TF-IDF, cần models/tfidf_vihos.joblib): recall độc hại + FPR trên văn bản ViHOS TEST thật sau khi
  biến đổi tự động (seed cố định), thô và sau chuẩn hóa `joined` của tầng rule.
  -> results/adversarial_models_vihos.json (synthetic=False: nguồn là văn bản thật, biến đổi tự động).
- Tầng rule: chỉ chạy khi configs/rules.yaml có rule. Precision/recall trên ViHOS test (thật) ->
  results/rules_vihos_test.json; recall trước kiểu né trên câu dẫn tổng hợp -> results/smoke/ (synthetic=True).
  Từ điển trống thì in lý do bỏ qua và KHÔNG ghi file nào cho phần rule.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.adversarial import model_robustness, validate_adversarial_config  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.rule_eval import evaluate_rules, evasion_recall  # noqa: E402
from src.moderation.rules import Normalizer, load_rules  # noqa: E402


def _tfidf_predict():
    import joblib

    path = ROOT / load_config("tfidf")["output"]["model_path"]
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Chạy trước: python -m src.moderation.train_tfidf")
    model = joblib.load(path)
    return lambda texts: model.predict_proba_toxic(pd.Series(list(texts))).astype(float)


def main() -> None:
    setup_utf8()
    adv = load_config("adversarial")
    validate_adversarial_config(adv)
    norm = load_config("rules")["normalization"]
    leet = norm["leet_map"]
    seed = int(load_config("base")["seed"])
    splits, _ = build_vihos_splits()
    test = splits["test"]
    texts, labels = test["text"].tolist(), test["label"].to_numpy()

    joined = Normalizer(norm).joined
    predict = _tfidf_predict()
    metrics = {
        "p_word": adv["p_word"], "seed": seed, "in_scope": adv["in_scope"], "known_gaps": adv["known_gaps"],
        "raw_input": model_robustness(predict, texts, labels, adv, seed, leet),
        "rule_normalized_input_joined": model_robustness(predict, texts, labels, adv, seed, leet, transform=joined),
    }
    out = write_report(
        adv["output"]["models_report"], metrics,
        meta={"dataset": "vihos", "split": "test", "synthetic": False, "model": "tfidf_char_word_lr",
              "perturbation": "automatic, seeded, applied to real ViHOS test texts"},
    )
    print(f"Written: {out}")

    ruleset = load_rules()
    if not ruleset.rules:
        print("Skip rule layer: configs/rules.yaml has no rules (lexicon is for the author to approve).")
        return
    ev = evaluate_rules(ruleset, texts, labels)
    print(f"Written: {write_report(adv['output']['rules_vihos_report'], ev, meta={'dataset': 'vihos', 'split': 'test', 'synthetic': False, 'model': 'rules'})}")
    evasion = evasion_recall(ruleset, adv, seed, leet)
    print(f"Written: {write_report(adv['output']['rules_report'], evasion, meta={'dataset': 'carriers', 'split': 'synthetic_carriers', 'synthetic': True, 'model': 'rules'})}")


if __name__ == "__main__":
    main()
