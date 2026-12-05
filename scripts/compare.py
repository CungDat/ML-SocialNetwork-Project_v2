"""Dựng bảng so sánh từ results/*.json (chỉ file reportable=true). Ghi results/comparison.md.

Chạy: python scripts/compare.py
Mọi số trong bảng đọc từ JSON hoặc tính xác định từ chúng (precision theo prevalence, công thức ở chú thích);
không nhập tay. Ô thiếu số liệu ghi rõ lý do (configs/compare.yaml), không để trống im lặng.
Phần "Phụ lục" giữ nguyên bảng phẳng mọi kết quả phân loại reportable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import ROOT, load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402

COLUMNS = [
    ("model", "Mô hình"),
    ("dataset", "Dữ liệu"),
    ("split", "Split"),
    ("n", "n"),
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("toxic_f1", "F1 (độc hại)"),
    ("pr_auc", "PR-AUC"),
    ("ece", "ECE"),
]
WARN = "⚠"
UNCONFIRMED = ("placeholder", "chosen_on_val")  # chưa chọn trên gold


# ----------------------------- bảng phẳng (phụ lục) -------------------------------
def _row(path: Path) -> dict | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    meta, m = payload["meta"], payload["metrics"]
    if not meta.get("reportable", False) or "accuracy" not in m:
        return None
    return {
        "name": path.stem,
        "model": meta.get("model", path.stem),
        "dataset": meta.get("dataset", ""),
        "split": meta.get("split", ""),
        "n": m.get("n"),
        "accuracy": m.get("accuracy"),
        "macro_f1": m.get("macro_f1"),
        "toxic_f1": m.get("per_class", {}).get("toxic", {}).get("f1"),
        "pr_auc": m.get("pr_auc"),
        "ece": m.get("ece"),
    }


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _fmt_delta(v) -> str:
    """Thay đổi có dấu; không in "-0.0000"."""
    if v is None:
        return "-"
    return f"{(0.0 if abs(v) < 5e-5 else v):+.4f}"


def build_table(rows: list[dict]) -> str:
    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    sep = "|" + "|".join("---" for _ in COLUMNS) + "|"
    body = ["| " + " | ".join(_fmt(r[k]) for k, _ in COLUMNS) + " |" for r in rows]
    return "\n".join([header, sep, *body]) + "\n"


# ----------------------------- trích ô hệ thống x tập ------------------------------
def precision_at_prevalence(recall_toxic: float, recall_clean: float, prevalence: float) -> float | None:
    """P(độc hại | bị gắn cờ) khi prevalence = prevalence, giả định TPR/TNR không đổi theo prevalence."""
    tp = recall_toxic * prevalence
    fp = (1.0 - recall_clean) * (1.0 - prevalence)
    return tp / (tp + fp) if tp + fp > 0 else None


def extract_cell(payload: dict, view: str | None = None) -> dict | None:
    """Chuẩn hóa hai dạng kết quả (phân loại đầy đủ / ma trận nhầm lẫn) về cùng bộ chỉ số. None nếu không nhận ra."""
    meta, m = payload.get("meta", {}), payload.get("metrics", {})
    if not meta.get("reportable", False):
        return None
    if view:
        m = m.get(view)
        if not isinstance(m, dict):
            return None
    status = meta.get("thresholds_status") or payload.get("metrics", {}).get("thresholds_status")
    if "per_class" in m:
        pc = m["per_class"]
        return {"n": m.get("n"), "accuracy": m.get("accuracy"), "macro_f1": m.get("macro_f1"),
                "toxic_f1": pc.get("toxic", {}).get("f1"), "pr_auc": m.get("pr_auc"), "ece": m.get("ece"),
                "recall_toxic": pc.get("toxic", {}).get("recall"), "recall_clean": pc.get("clean", {}).get("recall"),
                "thresholds_status": status}
    if {"tp", "fp", "fn", "tn"} <= set(m) and m.get("evaluated", True) is not False:
        tp, fp, fn, tn = m["tp"], m["fp"], m["fn"], m["tn"]
        n = tp + fp + fn + tn
        f1_tox = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        f1_cln = 2 * tn / (2 * tn + fn + fp) if 2 * tn + fn + fp else None
        macro = (f1_tox + f1_cln) / 2 if f1_tox is not None and f1_cln is not None else None
        return {"n": n, "accuracy": (tp + tn) / n if n else None, "macro_f1": macro, "toxic_f1": f1_tox,
                "pr_auc": None, "ece": None,
                "recall_toxic": tp / (tp + fn) if tp + fn else None,
                "recall_clean": tn / (tn + fp) if tn + fp else None, "thresholds_status": status}
    return None


def _load(results: Path, name: str) -> dict | None:
    path = results / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _reason(cfg: dict, system: dict, set_id: str) -> str:
    reasons = system.get("reasons", {})
    return reasons.get(set_id) or cfg.get("set_reasons", {}).get(set_id) or reasons.get("default") \
        or "chưa có file kết quả"


def collect_cells(results: Path, cfg: dict) -> tuple[dict, list[tuple[str, str, str]]]:
    cells, missing = {}, []
    for system in cfg["systems"]:
        for s in cfg["sets"]:
            payload = _load(results, system["files"][s["id"]])
            cell = extract_cell(payload, system.get("view")) if payload else None
            if cell is None:
                why = _reason(cfg, system, s["id"]) if payload is None else "file có nhưng không phải kết quả reportable"
                missing.append((system["label"], s["label"], why))
            else:
                if system.get("calibration"):
                    cal = _load(results, system["calibration"])
                    ev = (cal or {}).get("metrics", {}).get("test_eval", {})
                    cell["ece_calibrated"] = ev.get("after", {}).get("ece_positive_class")
                cells[(system["id"], s["id"])] = cell
    return cells, missing


# ----------------------------- các phần của báo cáo --------------------------------
def _md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _label_with_warning(system: dict, cell: dict) -> str:
    warn = f" {WARN}" if cell.get("thresholds_status") in UNCONFIRMED else ""
    return system["label"] + warn


def build_main_table(cfg: dict, cells: dict) -> str:
    rows = []
    for system in cfg["systems"]:
        for s in cfg["sets"]:
            c = cells.get((system["id"], s["id"]))
            if c is None:
                continue
            rows.append([_label_with_warning(system, c), s["label"], _fmt(c["n"]), _fmt(c["accuracy"]),
                         _fmt(c["macro_f1"]), _fmt(c["toxic_f1"]), _fmt(c["pr_auc"]), _fmt(c["ece"]),
                         _fmt(c.get("ece_calibrated"))])
    if not rows:
        return "_Chưa có ô nào có số liệu._\n"
    return _md(["Hệ thống", "Tập", "n", "Accuracy", "Macro-F1", "F1 (độc hại)", "PR-AUC", "ECE thô", "ECE hiệu chỉnh"], rows)


def build_prevalence_table(cfg: dict, cells: dict) -> str:
    prevs = cfg["prevalences"]
    rows = []
    for system in cfg["systems"]:
        for s in cfg["sets"]:
            c = cells.get((system["id"], s["id"]))
            if c is None or c["recall_toxic"] is None or c["recall_clean"] is None:
                continue
            rows.append([_label_with_warning(system, c), s["label"], _fmt(c["recall_toxic"]), _fmt(c["recall_clean"])]
                        + [_fmt(precision_at_prevalence(c["recall_toxic"], c["recall_clean"], p)) for p in prevs])
    if not rows:
        return "_Chưa có số liệu._\n"
    header = ["Hệ thống", "Tập", "Recall độc hại", "Recall sạch"] + [f"Precision @ {p:.0%}" for p in prevs]
    return _md(header, rows)


def build_adversarial_table(results: Path, cfg: dict) -> str:
    payload = _load(results, cfg["adversarial_report"])
    if payload is None or not payload.get("meta", {}).get("reportable", False):
        return "_Chưa có kết quả adversarial (chạy `python scripts/eval_adversarial.py`)._\n"
    m = payload["metrics"]
    raw, norm = m["raw_input"], m["rule_normalized_input_joined"]
    head = (f"Recall độc hại gốc (chưa biến đổi): thô {_fmt(raw['unperturbed']['recall'])}, "
            f"sau chuẩn hóa `joined` {_fmt(norm['unperturbed']['recall'])}; "
            f"FPR gốc: thô {_fmt(raw['unperturbed']['fpr'])}, sau chuẩn hóa {_fmt(norm['unperturbed']['fpr'])}. "
            f"n độc hại = {raw['n_toxic']}, n sạch = {raw['n_clean']}, p_word = {m['p_word']}, seed = {m['seed']}.\n\n")
    rows = []
    for kind, v in raw["per_kind"].items():
        w = norm["per_kind"][kind]
        rows.append([kind, "trong phạm vi" if v["in_scope"] else "lỗ hổng đã biết", _fmt(v["recall"]),
                     _fmt_delta(-v["recall_drop"]), _fmt(w["recall"]), _fmt_delta(-w["recall_drop"]),
                     _fmt(v["fpr"]), _fmt(w["fpr"])])
    return head + _md(["Kiểu biến đổi", "Phạm vi", "Recall thô", "Δ thô", "Recall sau chuẩn hóa", "Δ chuẩn hóa",
                       "FPR thô", "FPR chuẩn hóa"], rows)


def build_missing_list(missing: list[tuple[str, str, str]]) -> str:
    if not missing:
        return "_Mọi ô đã có số liệu._\n"
    return "\n".join(f"- **{sys_}** trên **{set_}**: {why}" for sys_, set_, why in missing) + "\n"


def build_report(results: Path, cfg: dict) -> str:
    cells, missing = collect_cells(results, cfg)
    statuses = {c.get("thresholds_status") for c in cells.values()} & set(UNCONFIRMED)
    rows = []
    for p in sorted(results.glob("*.json")):
        r = _row(p)
        if r is not None:
            rows.append(r)
    parts = [
        "# Bảng so sánh (tự sinh bởi scripts/compare.py, không sửa tay)\n",
        "## 1. Hệ thống × tập đánh giá\n",
        build_main_table(cfg, cells),
    ]
    if "chosen_on_val" in statuses:
        parts.append(f"{WARN} **Ngưỡng chọn trên ViHOS val** (`configs/thresholds.yaml: status: chosen_on_val`), "
                     "chưa phải trên test vàng: hàng pipeline chưa phải kết quả cuối.\n")
    if "placeholder" in statuses:
        parts.append(f"{WARN} **Ngưỡng chưa chọn trên gold** (`configs/thresholds.yaml: status: placeholder`): "
                     "hàng pipeline chỉ cho thấy hành vi của ngưỡng mặc định, chưa phải kết quả cuối.\n")
    parts += [
        "ECE thô là ECE theo độ tin cậy của lớp dự đoán (`evaluate.py`); ECE hiệu chỉnh là ECE theo P(độc hại) "
        "trên test sau temperature scaling fit trên val (`calibrate.py`). Hai định nghĩa khác nhau, "
        "so sánh trực tiếp hai cột này chỉ mang tính tham khảo.\n",
        "## 2. Precision theo prevalence (REVIEW F-03)\n",
        build_prevalence_table(cfg, cells),
        "Precision@p = TPR·p / (TPR·p + (1−TNR)·(1−p)), với TPR/TNR là recall độc hại/sạch của chính hàng đó. "
        "Đây là **ước tính** giả định TPR/TNR không đổi khi prevalence đổi và tập test đại diện; không phải đo trực tiếp. "
        "Tập ViHOS có prevalence khoảng 49%, không phải của nền tảng thật.\n",
        "## 3. Độ bền trước biến đổi né tránh (adversarial)\n",
        build_adversarial_table(results, cfg),
        "Văn bản ViHOS test thật, biến đổi tự động có seed; Δ là thay đổi so với recall gốc. "
        "Chuẩn hóa `joined` là góc nhìn khử né tránh của tầng rule (`rules.py`) áp lên văn bản trước khi vào mô hình.\n",
        "## 4. Chưa có số liệu\n",
        build_missing_list(missing),
        "## Phụ lục: mọi kết quả phân loại reportable\n",
    ]
    parts.append(build_table(rows) if rows else "_Không có._\n")
    return "\n".join(parts)


def main() -> None:
    setup_utf8()
    results = ROOT / load_config("base")["paths"]["results"]
    cfg = load_config("compare")
    if not any(results.glob("*.json")):
        raise SystemExit("Không có file results/*.json nào để so sánh.")
    out = results / "comparison.md"
    out.write_text(build_report(results, cfg), encoding="utf-8")
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
