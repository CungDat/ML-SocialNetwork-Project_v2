"""Đo mô hình trên bộ NHÃN THAY THẾ do AI gán (một người gán, không kappa). KHÔNG PHẢI test vàng.

python scripts/eval_ai_proxy.py            # đọc data/gold/ai_proxy/proxy_labeled.csv (git-ignore)
Kết quả ghi results/ai_proxy_ptit_eval.json, gắn nhãn AI_PROXY. Không dùng để đặt thresholds.status=chosen_on_gold.
Ít mẫu dương thì chỉ báo số đếm, không báo tỉ lệ nghe chắc chắn.
"""
from __future__ import annotations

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
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.rules import load_rules  # noqa: E402
from scripts.eval_gold import load_active_scorer  # noqa: E402

PATH = ROOT / "data" / "gold" / "ai_proxy" / "proxy_labeled.csv"


def main() -> int:
    setup_utf8()
    df = pd.read_csv(PATH, encoding="utf-8", dtype=str, keep_default_na=False)
    pre = load_config("data")["preprocess"]
    texts = [normalize_text(t, pre) for t in df["text"]]
    y = df["label"].isin(["OFFENSIVE", "HATE"]).to_numpy().astype(int)
    scorer = load_active_scorer()
    probs = np.array([scorer.score(t) for t in texts])
    engine = DecisionEngine.from_config()
    ruleset = load_rules(engine.policy)
    ladder = engine.thresholds["default"]
    low, high = ladder["low"], ladder["high"]
    pos, neg = probs[y == 1], probs[y == 0]
    auc = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) if len(pos) else None
    metrics = {
        "label": "AI_PROXY",
        "note": "nhãn do AI gán, một người, không kappa; KHÔNG phải test vàng",
        "n": int(len(y)), "n_toxic": int(y.sum()), "n_clean": int((y == 0).sum()),
        "thresholds": {"low": low, "high": high, "status": engine.thresholds["status"]},
        "toxic_at_or_above_low": int((pos >= low).sum()), "toxic_at_or_above_high": int((pos >= high).sum()),
        "clean_at_or_above_low": int((neg >= low).sum()), "clean_at_or_above_high": int((neg >= high).sum()),
        "auc_pos_vs_neg": auc,
        "missed_toxic_ids": df.loc[(y == 1) & (probs < low), "id"].tolist(),
        "flagged_clean_ids": df.loc[(y == 0) & (probs >= low), "id"].tolist(),
        "toxic_prob_median": float(np.median(pos)) if len(pos) else None,
        "reliability": "quá ít mẫu dương để chọn hay xác nhận ngưỡng" if y.sum() < 30 else "đủ mẫu để tham khảo",
    }
    write_report("ai_proxy_ptit_eval", metrics,
                 meta={"dataset": "ai_proxy_ptit", "split": "proxy", "synthetic": False,
                       "model_version": scorer.model_version, "n_rules": len(ruleset.rules)})
    print({k: v for k, v in metrics.items() if k not in ("missed_toxic_ids", "flagged_clean_ids")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
