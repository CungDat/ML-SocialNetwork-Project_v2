"""Tạo đợt câu cần người gán để HUẤN LUYỆN (không phải test): lấy từ nguồn PTIT đã che, bỏ câu đã nằm trong gold.

python scripts/make_train_batch.py        -> data/gold/train_batch/to_label.csv (git-ignore)
Một nửa lớn là câu mô hình hiện tại chấm điểm cao nhất (để có nhiều câu vi phạm), phần còn lại ngẫu nhiên.
Điểm không được ghi ra file. Vì chọn theo mô hình, tập này KHÔNG dùng để đánh giá.
Gán bằng: $env:GOLD_FILE = "data/gold/train_batch/to_label.csv"; python tasks.py label --annotator a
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


def select_batch(pool: pd.DataFrame, probs: np.ndarray, n_high: int, n_random: int, seed: int) -> pd.DataFrame:
    order = np.argsort(-np.asarray(probs), kind="stable")
    high, rest = order[:n_high], order[n_high:]
    rng = np.random.default_rng(seed)
    picked = np.concatenate([high, rng.choice(rest, size=min(n_random, len(rest)), replace=False)])
    rng.shuffle(picked)
    return pool.iloc[picked][["id", "text"]].reset_index(drop=True)


def main() -> int:
    setup_utf8()
    from scripts.eval_gold import load_active_scorer
    from src.data.load_vihos import load_vihos_raw
    from src.data.preprocess import dedup_key, loose_key, normalize_text
    from src.moderation.annotation import build_template

    cfg, batch_cfg = load_config("gold"), load_config("gold")["train_batch"]
    out = ROOT / batch_cfg["to_label"]
    if out.exists():
        print(f"Từ chối: {out} đã tồn tại (có thể chứa nhãn đã gán).", file=sys.stderr)
        return 2
    source = pd.read_csv(ROOT / batch_cfg["source"], encoding="utf-8", dtype=str, keep_default_na=False)
    gold = pd.read_csv(ROOT / cfg["paths"]["to_label"], encoding="utf-8", dtype=str, keep_default_na=False)
    used = pd.concat([load_vihos_raw()["text"], gold["text"]])
    seed = int(load_config("base")["seed"])
    pool, _ = build_template(source, "text", len(source), seed, set(used.map(dedup_key)), set(used.map(loose_key)))
    scorer, pre = load_active_scorer(), load_config("data")["preprocess"]
    probs = np.array([scorer.score(normalize_text(t, pre)) for t in pool["text"]])
    batch = select_batch(pool, probs, batch_cfg["n_high"], batch_cfg["n_random"], seed)
    sheet = batch.reindex(columns=list(pool.columns)).fillna("")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out, index=False, encoding="utf-8")
    print(f"Written: {out} ({len(sheet)} câu từ {len(pool)} câu còn lại)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
