"""Dựng bảng và biểu đồ cho báo cáo từ results/ (python tasks.py report). Không nhập tay số nào.

Ghi results/report/tables.md và results/report/figures/*.png. Phần mô phỏng mang chữ MÔ PHỎNG ở tiêu đề
(biểu đồ: tiền tố mo_phong_ và tiêu đề trong hình). Nhận định về số liệu do người viết báo cáo.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.config import load_config  # noqa: E402
from src.common.console import setup_utf8  # noqa: E402


def _load(results: Path, name: str) -> dict | None:
    path = results / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


FORMATS = {
    "f": lambda v: f"{v:.4f}",
    "f2": lambda v: f"{v:.2f}",
    "d": lambda v: f"{v:d}",
    "ms": lambda v: f"{v:.1f}",
    "s": str,
}


def _lookup(value, path: str):
    """Đường dẫn chấm; khóa có thể chứa dấu chấm (vd "0.05"), nên thử khớp khóa dài nhất trước."""
    parts = path.split(".")
    while parts:
        if isinstance(value, list):
            value, parts = value[int(parts[0])], parts[1:]
            continue
        for n in range(len(parts), 0, -1):
            key = ".".join(parts[:n])
            if isinstance(value, dict) and key in value:
                value, parts = value[key], parts[n:]
                break
        else:
            raise KeyError(path)
    return value


def render_template(text: str, results: Path, allow_missing: bool = False) -> str:
    """Thay {{tên_file|đường.dẫn|định_dạng}} bằng số trong results/<tên_file>.json (metrics)."""
    def fill(match: re.Match) -> str:
        name, path, *fmt = match.group(1).split("|")
        try:
            payload = _load(results, name)
            if payload is None:
                raise KeyError(name)
            return FORMATS[fmt[0] if fmt else "f"](_lookup(payload["metrics"], path))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            if allow_missing:
                return "_(chưa có số liệu)_"
            raise ValueError(f"không điền được {match.group(0)}: {type(e).__name__}") from e

    return re.sub(r"\{\{([^{}]+)\}\}", fill, text)


def _table(header: list[str], rows: list[list]) -> str:
    def cell(v):
        return "-" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))

    return "\n".join(["| " + " | ".join(header) + " |", "|---" * len(header) + "|",
                      *["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]])


def _source(*payloads: tuple[str, dict]) -> str:
    return "Nguồn: " + "; ".join(f"`{n}.json` (commit {str(p['meta'].get('git_commit'))[:7]})" for n, p in payloads)


class Report:
    def __init__(self, results: Path, out: Path):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.results, self.out, self.plt = results, out, plt
        self.parts = ["# Bảng số liệu cho báo cáo (tự sinh bởi scripts/build_report.py, không sửa tay)"]
        (out / "figures").mkdir(parents=True, exist_ok=True)

    def section(self, title: str, body: str) -> None:
        self.parts.append(f"## {title}\n\n{body}")

    def save(self, fig, name: str) -> None:
        fig.tight_layout()
        fig.savefig(self.out / "figures" / name, dpi=150)
        self.plt.close(fig)

    def classification(self) -> None:
        rows, used = [], []
        for name, label in (("tfidf_vihos_test", "TF-IDF + LR"), ("phobert_vihos_test", "PhoBERT (1 seed)")):
            p = _load(self.results, name)
            if p:
                m = p["metrics"]
                rows.append([label, m["n"], m["accuracy"], m["macro_f1"], m["per_class"]["toxic"]["precision"],
                             m["per_class"]["toxic"]["recall"], m.get("pr_auc"), m.get("ece")])
                used.append((name, p))
        body = (_table(["Mô hình", "n", "Accuracy", "Macro-F1", "Precision độc hại", "Recall độc hại", "PR-AUC", "ECE"],
                       rows) + "\n\n" + _source(*used)) if rows else "_chưa có kết quả phân loại_"
        self.section("Phân loại trên test ViHOS", body)

    def calibration(self) -> None:
        rows, used = [], []
        for model in ("tfidf", "phobert"):
            name = f"calibration_{model}_vihos"
            p = _load(self.results, name)
            if not p:
                continue
            m = p["metrics"]
            used.append((name, p))
            for tag, label in (("before", "trước"), ("after", "sau")):
                e = m["test_eval"][tag]
                rows.append([model, label, m["temperature"], e["nll"], e["brier"], e["ece_positive_class"]])
            fig, ax = self.plt.subplots(figsize=(4.5, 4.5))
            ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
            for key, label in (("reliability_test_before", "trước"), ("reliability_test_after", "sau")):
                bins = [b for b in m[key] if b["n"]]
                ax.plot([b["mean_p"] for b in bins], [b["frac_positive"] for b in bins], marker="o", label=label)
            ax.set(xlabel="P(độc hại) trung bình", ylabel="Tỉ lệ độc hại thật", title=f"Reliability {model} (test ViHOS)")
            ax.legend()
            self.save(fig, f"reliability_{model}.png")
        body = (_table(["Mô hình", "Hiệu chỉnh", "T", "NLL", "Brier", "ECE (lớp dương)"], rows) + "\n\n"
                + _source(*used)) if rows else "_chưa có kết quả hiệu chỉnh_"
        self.section("Hiệu chỉnh xác suất (test ViHOS)", body)

    def adversarial(self) -> None:
        name = "adversarial_models_vihos"
        p = _load(self.results, name)
        if not p:
            self.section("Độ bền trước né tránh", "_chưa có kết quả adversarial_")
            return
        raw, norm = p["metrics"]["raw_input"], p["metrics"]["rule_normalized_input_joined"]
        kinds = list(raw["per_kind"])
        rows = [["(gốc)", raw["unperturbed"]["recall"], norm["unperturbed"]["recall"]]]
        rows += [[k, raw["per_kind"][k]["recall"], norm["per_kind"][k]["recall"]] for k in kinds]
        fig, ax = self.plt.subplots(figsize=(9, 4))
        x = range(len(rows))
        ax.bar([i - 0.2 for i in x], [r[1] for r in rows], 0.4, label="thô")
        ax.bar([i + 0.2 for i in x], [r[2] for r in rows], 0.4, label="sau chuẩn hóa")
        ax.set_xticks(list(x), [r[0] for r in rows], rotation=45, ha="right")
        ax.set(ylabel="Recall độc hại", title="TF-IDF trước biến đổi né tránh (test ViHOS)")
        ax.legend()
        self.save(fig, "adversarial_recall.png")
        self.section("Độ bền trước né tránh", _table(["Biến đổi", "Recall thô", "Recall sau chuẩn hóa"], rows)
                     + "\n\n" + _source((name, p)))

    def latency(self) -> None:
        rows, used = [], []
        for name, label in (("latency_service_local_phobert", "/moderate PhoBERT, máy cục bộ"),
                            ("latency_service_local", "/moderate TF-IDF, máy cục bộ"),
                            ("latency_service_docker", "/moderate TF-IDF, Docker")):
            p = _load(self.results, name)
            if p:
                ms = p["metrics"]["latency_ms"]
                rows.append([label, p["metrics"]["n"], ms["p50"], ms["p95"], ms["p99"], ms["max"]])
                used.append((name, p))
        body = (_table(["Đích", "n", "p50 (ms)", "p95 (ms)", "p99 (ms)", "max (ms)"], rows) + "\n\n"
                + _source(*used)) if rows else "_chưa có số đo độ trễ_"
        self.section("Độ trễ kiểm duyệt (tải tuần tự)", body)

    def newsfeed(self) -> None:
        folder = self.results / "simulated"
        name = "newsfeed_robustness"
        p = _load(folder, name)
        if not p:
            self.section("MÔ PHỎNG - newsfeed", "_chưa có kết quả newsfeed mô phỏng_")
            return
        s = p["metrics"]["summary"]
        key = s["primary_metric"]
        systems = s["systems"]
        rows = [[n, v[key]["mean"], v[key]["sd"], v["mrr"]["mean"], v["mrr"]["sd"]] for n, v in systems.items()]
        self.section(f"MÔ PHỎNG - newsfeed, {s['n_seeds']} seed", _table(
            ["Hệ thống", key, "sd", "MRR", "sd"], rows) + "\n\n" + _source((f"simulated/{name}", p)))
        ab = sorted(s["ablation"].items(), key=lambda kv: -kv[1]["mean"])
        self.section("MÔ PHỎNG - ablation newsfeed", _table(
            ["Nhóm bỏ đi", "đóng góp", "sd", "seed dương", "seed có khoảng trên 0"],
            [[g, v["mean"], v["sd"], v["seeds_positive"], v["seeds_ci_above_zero"]] for g, v in ab]))
        for file, title, labels, values, errors in (
            ("mo_phong_newsfeed_systems.png", f"MÔ PHỎNG: {key} qua {s['n_seeds']} seed", list(systems),
             [v[key]["mean"] for v in systems.values()], [v[key]["sd"] for v in systems.values()]),
            ("mo_phong_newsfeed_ablation.png", f"MÔ PHỎNG: đóng góp từng nhóm feature ({key})", [g for g, _ in ab],
             [v["mean"] for _, v in ab], [v["sd"] for _, v in ab])):
            fig, ax = self.plt.subplots(figsize=(8, 4))
            ax.bar(range(len(labels)), values, yerr=errors, capsize=3)
            ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
            ax.set_title(title)
            self.save(fig, file)
        ranks, used = [], []
        for label, title in (("local", "máy cục bộ"), ("docker", "Docker")):
            r = _load(folder, f"latency_rank_{label}")
            if r:
                ms = r["metrics"]["latency_ms"]
                ranks.append([title, r["metrics"]["n"], ms["p50"], ms["p95"], ms["p99"]])
                used.append((f"simulated/latency_rank_{label}", r))
        if ranks:
            self.section("MÔ PHỎNG - độ trễ /rank (tải tuần tự)", _table(
                ["Đích", "n", "p50 (ms)", "p95 (ms)", "p99 (ms)"], ranks) + "\n\n" + _source(*used))

    def write(self) -> Path:
        for build in (self.classification, self.calibration, self.adversarial, self.latency, self.newsfeed):
            build()
        path = self.out / "tables.md"
        path.write_text("\n\n".join(self.parts) + "\n", encoding="utf-8")
        return path


def main(argv: list[str] | None = None) -> int:
    setup_utf8()
    results = ROOT / load_config("base")["paths"]["results"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(results))
    p.add_argument("--out", default=str(results / "report"))
    a = p.parse_args(argv)
    print(f"Written: {Report(Path(a.results), Path(a.out)).write()}")
    template = ROOT / "docs" / "report" / "draft_template.md"
    try:
        draft = render_template(template.read_text(encoding="utf-8"), Path(a.results))
    except ValueError as e:
        print(f"Bỏ qua nháp báo cáo: {e}")
    else:
        target = Path(a.out) / "report_draft.md"
        target.write_text(draft, encoding="utf-8")
        print(f"Written: {target}")
    nf_template = ROOT / "docs" / "report" / "newsfeed_template.md"
    if nf_template.exists():
        nf_rendered = render_template(nf_template.read_text(encoding="utf-8"), Path(a.results), allow_missing=True)
        nf_target = Path(a.out) / "newsfeed.md"
        nf_target.write_text(nf_rendered, encoding="utf-8")
        print(f"Written: {nf_target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
