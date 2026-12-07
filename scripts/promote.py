"""So sánh ứng viên với bản đang dùng, rồi (chỉ khi có --yes và qua cổng) đổi con trỏ (Slice 4.3).

python tasks.py promote <id>             # chỉ so sánh, không đổi gì
python tasks.py promote <id> --yes       # promote nếu qua cổng
python tasks.py promote --rollback --yes # quay lại bản trước (không qua cổng)
--allow-demo: cho promote ứng viên train bằng nhãn demo (chỉ để trình diễn).
Service chỉ nạp bản mới sau khi KHỞI ĐỘNG LẠI. Mã thoát: 0 xong, 1 lỗi, 2 từ chối, 3 trượt cổng.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402
from src.data.load_vihos import build_vihos_splits  # noqa: E402
from src.moderation import registry  # noqa: E402
from src.moderation.decision import DecisionEngine  # noqa: E402
from src.moderation.evaluate import write_report  # noqa: E402
from src.moderation.promotion import PromotionError, compare, gate, gate_dataset  # noqa: E402
from src.moderation.rules import load_rules  # noqa: E402
from services.moderation.factory import load_bundle_scorer, load_scorer  # noqa: E402


def gold_dev_path() -> Path:
    return ROOT / load_config("gold")["paths"]["dev"]


def export_texts() -> list[str]:
    folder = ROOT / load_config("feedback")["output_dir"]
    texts = []
    for path in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
        texts += [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return list(dict.fromkeys(texts))


def load_pair(registry_dir: Path, candidate: Path):
    """(scorer đang dùng, scorer ứng viên)."""
    cfg = load_config("service")
    tfidf_cfg = {**cfg, "scorer": {**cfg["scorer"], "kind": "tfidf"}}  # registry chỉ chứa TF-IDF
    active = load_scorer(tfidf_cfg, registry_dir=registry_dir)
    if active is None:
        raise PromotionError("không nạp được mô hình đang dùng nên không so sánh được")
    return active, load_bundle_scorer(cfg, candidate)


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    cfg = load_config("feedback")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle_id", nargs="?")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--rollback", action="store_true")
    p.add_argument("--allow-demo", action="store_true")
    p.add_argument("--registry", default=str(ROOT / cfg["registry_dir"]))
    a = p.parse_args(argv)
    reg = Path(a.registry)
    if bool(a.bundle_id) == a.rollback:
        print("Cần đúng một trong hai: <id> hoặc --rollback.", file=sys.stderr)
        return 2
    try:
        if a.rollback:
            if not a.yes:
                print(f"Đang dùng: {registry.active_id(reg) or 'mô hình mặc định'}. Thêm --yes để quay lại bản trước.")
                return 0
            now = registry.rollback(reg)
            print(f"Đã quay lại: {now or 'mô hình mặc định'}. Khởi động lại service để nạp.")
            return 0

        candidate = registry.bundle_path(reg, a.bundle_id)
        manifest = registry.verify_bundle(candidate)
        demo = manifest.get("demo") is not False
        if demo and not a.allow_demo:
            print("Từ chối: ứng viên train bằng nhãn demo. Chỉ để trình diễn thì thêm --allow-demo.", file=sys.stderr)
            return 2
        if registry.active_id(reg) == a.bundle_id:
            print("Ứng viên này đang được dùng.", file=sys.stderr)
            return 2
        splits, _ = build_vihos_splits()
        name, texts, labels = gate_dataset(splits, gold_dev_path(), manifest)
        active, cand = load_pair(reg, candidate)
        engine = DecisionEngine.from_config()
        report = compare(active, cand, texts, labels, engine, load_rules(engine.policy), export_texts())
        max_drop = cfg["promotion"]["max_macro_f1_drop"]
        passed, reason = gate(report, max_drop)
        previous = registry.active_id(reg)
        activate = passed and a.yes
        if activate:
            registry.activate(reg, a.bundle_id)
        write_report(f"promotion_{a.bundle_id}", {
            **report, "gate_passed": passed, "max_macro_f1_drop": max_drop, "activated": activate,
            "previous_active": previous or "default", "candidate": a.bundle_id,
        }, meta={"dataset": "gold" if name == "gold_dev" else "vihos", "split": name, "synthetic": demo,
                 "model": a.bundle_id, "thresholds_status": engine.thresholds["status"]})
    except (registry.BundleError, PromotionError, FileNotFoundError, ValueError) as e:
        print(f"PROMOTE LỖI: {e}", file=sys.stderr)
        return 1
    g = report["gate_set"]
    print(f"Tập cổng: {name} (n={g['n']}). {reason}. Quyết định đổi: {g['decisions_changed']}.")
    if name == "val":
        print("Chưa có gold_dev: cổng dựa trên ViHOS val.")
    if not passed:
        return 3
    if not activate:
        print("Chưa đổi gì. Thêm --yes để promote.")
        return 0
    print(f"Đã promote {a.bundle_id}. Khởi động lại service để nạp.")
    if engine.thresholds["status"] != "placeholder":
        print("CẢNH BÁO: ngưỡng được chọn cho mô hình cũ; hãy kiểm lại trên gold_dev.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
