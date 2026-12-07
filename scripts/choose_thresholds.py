"""Chọn ngưỡng cho nhãn độc hại mặc định trên ViHOS VAL theo tiêu chí khai báo trước.

python scripts/choose_thresholds.py           # chỉ ghi results/threshold_selection_val.json
python scripts/choose_thresholds.py --apply   # đồng thời ghi configs/thresholds.yaml (status: chosen_on_val)
Ngưỡng HATE không chọn được từ dữ liệu này (rule khớp quá ít câu) nên giữ nguyên. Val này cũng là tập fit
nhiệt độ hiệu chỉnh. Kết quả KHÔNG thay cho test vàng.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.ops import threshold_curve  # noqa: E402
from src.moderation.policy import load_policy, validate_thresholds  # noqa: E402
from src.moderation.rules import load_rules  # noqa: E402
from src.moderation.selection import SelectionError, select_band  # noqa: E402
from services.moderation.factory import load_scorer  # noqa: E402

HEADER = """# Ngưỡng trên P(độc hại) ĐÃ HIỆU CHỈNH. p < low -> vùng low ; low <= p < high -> mid ; p >= high -> high.
# status: chosen_on_val = default/OFFENSIVE do scripts/choose_thresholds.py chọn trên ViHOS VAL theo
# configs/quality.yaml: selection (người dùng giao AI chọn ngày 2026-12-05). KHÔNG phải test vàng.
# HATE: không đủ dữ liệu để chọn, giữ giá trị đặt tay. Chỉ ghi chosen_on_gold sau khi chọn trên gold do NGƯỜI gán.
"""


def write_thresholds(path: Path, base: dict, band: dict) -> None:
    new = {
        "status": "chosen_on_val",
        "default": dict(band),
        "per_label": {"OFFENSIVE": dict(band), "HATE": dict(base["per_label"]["HATE"])},
        "tightened_for_new_accounts": dict(base["tightened_for_new_accounts"]),
    }
    validate_thresholds(new, load_policy())
    path.write_text(HEADER + yaml.safe_dump(new, allow_unicode=True, sort_keys=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apply", action="store_true")
    a = p.parse_args(argv)
    quality = load_config("quality")
    cfg, base = quality["selection"], load_config("thresholds")
    scorer = load_scorer(load_config("service"), model_path=ROOT / load_config("tfidf")["output"]["model_path"])
    if scorer is None:
        print("LỖI: chưa có mô hình TF-IDF; chạy python tasks.py results", file=sys.stderr)
        return 1
    val = build_vihos_splits()[0]["val"]
    probs = scorer.score_many(pd.Series(val["text"].tolist()))
    y = val["label"].to_numpy()
    try:
        band = select_band(y, probs, cfg, base["tightened_for_new_accounts"]["delta_high"])
    except SelectionError as e:
        print(f"LỖI: {e}", file=sys.stderr)
        return 1
    rules = load_rules()
    rule_rows = int(sum(bool(rules.match(t)) for t in val["text"]))
    prevalences = quality["curve"]["prevalences"]
    out = write_report("threshold_selection_val", {
        "criteria": cfg, "chosen": band,
        "at_chosen": threshold_curve(y, probs, [band["low"], band["high"]], prevalences),
        "previous": base["default"], "n": int(len(y)), "n_val_rows_with_rule_hit": rule_rows,
        "hate_thresholds": "giữ nguyên: quá ít câu khớp rule để chọn",
    }, meta={"dataset": "vihos", "split": "val", "synthetic": False, "model": "tfidf+calibration",
             "caveat": "val cũng là tập fit nhiệt độ; không thay cho test vàng"})
    print(f"Ngưỡng chọn trên val: {json.dumps(band)}\nWritten: {out}")
    if a.apply:
        if load_config("thresholds")["status"] == "chosen_on_gold":
            print("Từ chối: ngưỡng hiện hành do người chọn trên gold, không ghi đè bằng ngưỡng val.", file=sys.stderr)
            return 2
        write_thresholds(ROOT / "configs" / "thresholds.yaml", base, band)
        print("Đã ghi configs/thresholds.yaml (status: chosen_on_val).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
