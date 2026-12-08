"""Lệnh dự án chạy được trên Windows/Colab/Linux (thay cho Makefile).

Dùng: python tasks.py <install|test|smoke|lint|clean|results|serve|retrain|promote|ui|serve-rec|report> [tùy chọn]
Luôn đặt PYTHONUTF8=1 để print tiếng Việt không sập trên console Windows.
"""
from __future__ import annotations

import argparse
import os
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


def run(*args: str) -> int:
    return subprocess.call([sys.executable, *args], cwd=ROOT, env=ENV)


def cmd_install(a: argparse.Namespace) -> int:
    files = ["requirements.txt"]
    if a.train:
        files.append("requirements-train.txt")
    if a.dev:
        files.append("requirements-dev.txt")
    if a.service:
        files.append("requirements-service.txt")
    if a.ui:
        files.append("requirements-ui.txt")
    if a.newsfeed:
        files.append("requirements-newsfeed.txt")
    if a.report:
        files.append("requirements-report.txt")
    code = 0
    for f in files:
        code = code or run("-m", "pip", "install", "-r", f)
    return code


def cmd_test(a: argparse.Namespace) -> int:
    extra = ["--cov=src", "--cov-report=term-missing"] if a.cov else []
    return run("-m", "pytest", "-q", *extra, *a.pytest_args)


def cmd_serve(a: argparse.Namespace) -> int:
    return run("-m", "uvicorn", "services.moderation.app:create_default_app", "--factory",
               "--host", a.host, "--port", a.port)


def cmd_retrain(a: argparse.Namespace) -> int:
    extra = ["--demo"] if a.demo else []
    if a.feedback is not None:
        extra += ["--feedback", *a.feedback]
    return run("scripts/retrain.py", *extra)


def cmd_promote(a: argparse.Namespace) -> int:
    extra = [a.bundle_id] if a.bundle_id else []
    extra += [flag for flag, on in (("--yes", a.yes), ("--rollback", a.rollback), ("--allow-demo", a.allow_demo)) if on]
    return run("scripts/promote.py", *extra)


def cmd_promote_feed(a: argparse.Namespace) -> int:
    extra = [a.bundle_id] if a.bundle_id else []
    extra += [flag for flag, on in (("--yes", a.yes), ("--rollback", a.rollback)) if on]
    if a.registry:
        extra += ["--registry", a.registry]
    return run("scripts/promote_feed.py", *extra)


def cmd_ui(a: argparse.Namespace) -> int:
    return run("-m", "streamlit", "run", "services/moderation_ui/app.py", "--server.address", "127.0.0.1",
               "--server.port", a.port, "--browser.gatherUsageStats", "false")


def cmd_ui_feed(a: argparse.Namespace) -> int:
    return run("-m", "streamlit", "run", "services/newsfeed_ui/app.py", "--server.address", "127.0.0.1",
               "--server.port", a.port, "--browser.gatherUsageStats", "false")


def cmd_serve_rec(a: argparse.Namespace) -> int:
    return run("-m", "uvicorn", "services.recommendation.app:create_default_app", "--factory",
               "--host", a.host, "--port", a.port)


PILOT_TOKEN_NAMES = (
    "MODERATOR_TOKEN",
    "BACKEND_TOKEN",
    "RECOMMENDATION_API_TOKEN",
    "RECOMMENDATION_ADMIN_TOKEN",
    "GATEWAY_API_TOKEN",
)


def resolve_pilot_tokens(env: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Lấy token từ env; thiếu hoặc < 16 ký tự thì sinh ngẫu nhiên riêng cho lần chạy này (không ghi file)."""
    tokens: dict[str, str] = {}
    generated: list[str] = []
    used: set[str] = set()
    for name in PILOT_TOKEN_NAMES:
        val = (env.get(name) or "").strip()
        if len(val) < 16 or val in used:
            val = secrets.token_hex(16)
            generated.append(name)
        tokens[name] = val
        used.add(val)
    return tokens, generated


def cmd_pilot(a: argparse.Namespace) -> int:
    """Chạy đồng thời moderation + live feed + gateway chỉ trên 127.0.0.1."""
    tokens, generated = resolve_pilot_tokens(dict(os.environ))
    mod_url = f"http://127.0.0.1:{a.mod_port}"
    feed_url = f"http://127.0.0.1:{a.feed_port}"
    gw_url = f"http://127.0.0.1:{a.gateway_port}"

    child_env = {
        **ENV,
        **tokens,
        "MODERATION_REQUIRE_TOKENS": "true",
        "RECOMMENDATION_MODE": "live",
        "MODERATION_URL": mod_url,
        "RECOMMENDATION_URL": feed_url,
    }
    print("=== Pilot stack (127.0.0.1 only) ===")
    print(f"  Moderation : {mod_url}")
    print(f"  Live Feed  : {feed_url}")
    print(f"  Gateway    : {gw_url}")
    if generated:
        print("Token tạm sinh cho lần chạy này (chỉ in ra màn hình, không ghi file):")
        for name in generated:
            print(f"  {name}={tokens[name]}")
    print("Nhấn Ctrl+C để dừng cả 3 tiến trình.", flush=True)

    specs = [
        ("moderation", ["-m", "uvicorn", "services.moderation.app:create_default_app", "--factory",
                        "--host", "127.0.0.1", "--port", str(a.mod_port)]),
        ("live-feed", ["-m", "uvicorn", "services.recommendation.app:create_default_app", "--factory",
                       "--host", "127.0.0.1", "--port", str(a.feed_port)]),
        ("gateway", ["-m", "uvicorn", "services.gateway.app:create_default_app", "--factory",
                     "--host", "127.0.0.1", "--port", str(a.gateway_port)]),
    ]
    procs: list[tuple[str, subprocess.Popen]] = []
    try:
        for label, cmd in specs:
            procs.append((label, subprocess.Popen([sys.executable, *cmd], cwd=ROOT, env=child_env)))
        while True:
            for label, proc in procs:
                code = proc.poll()
                if code is not None:
                    print(f"Tiến trình {label} dừng bất ngờ (mã {code}).", file=sys.stderr)
                    return code or 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        for _, proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for _, proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def cmd_report(_: argparse.Namespace) -> int:
    return run("scripts/build_report.py")


def cmd_label(a: argparse.Namespace) -> int:
    ENV["GOLD_ANNOTATOR"] = a.annotator
    return run("-m", "streamlit", "run", "scripts/label_app.py", "--server.address", "127.0.0.1",
               "--server.port", a.port, "--browser.gatherUsageStats", "false")


def cmd_merge_gold(a: argparse.Namespace) -> int:
    return run("scripts/merge_gold.py", *(["--force"] if a.force else []))


def cmd_redact(a: argparse.Namespace) -> int:
    extra: list[str] = []
    if a.db is not None:
        extra += ["--db", a.db]
    if a.days is not None:
        extra += ["--days", str(a.days)]
    if a.dry_run:
        extra.append("--dry-run")
    if a.enable:
        extra.append("--enable")
    return run("scripts/redact_pii.py", *extra)


def cmd_smoke(_: argparse.Namespace) -> int:
    return run("scripts/smoke.py")


def cmd_lint(_: argparse.Namespace) -> int:
    return run("-m", "compileall", "-q", "src", "services", "scripts", "tests", "tasks.py")


def cmd_clean(_: argparse.Namespace) -> int:
    for p in (ROOT / "results" / "smoke").glob("*.json"):
        p.unlink()
    for name in (".pytest_cache", ".hypothesis"):
        shutil.rmtree(ROOT / name, ignore_errors=True)
    cov = ROOT / ".coverage"
    if cov.exists():
        cov.unlink()
    return 0


# Thứ tự theo phụ thuộc: calibrate cần mô hình TF-IDF; pipeline cần nhiệt độ hiệu chỉnh; compare đọc tất cả.
# Kết quả PhoBERT sinh trên Colab (notebooks/colab_train_phobert.ipynb), không tái tạo ở đây.
RESULT_STEPS = [
    ("scripts/build_vihos_splits.py",),
    ("-m", "src.moderation.train_tfidf"),
    ("scripts/calibrate.py", "tfidf"),
    ("scripts/rule_evidence.py",),
    ("scripts/eval_adversarial.py",),
    ("scripts/eval_pipeline.py",),
    ("scripts/choose_thresholds.py",),
    ("scripts/near_duplicates.py",),
    ("scripts/compare.py",),
]
VOZ_STEP = ("scripts/analyze_voz.py",)
# Newsfeed trên dữ liệu MÔ PHỎNG (cần requirements-newsfeed.txt và cấu hình đã được duyệt).
# Chỉ chạy từ mã sạch: results/simulated/ từ chối mã chưa commit.
NEWSFEED_STEPS = [
    ("scripts/build_newsfeed_data.py",),
    ("scripts/build_newsfeed_features.py",),
    ("scripts/eval_newsfeed.py",),
    ("scripts/eval_newsfeed.py", "--robustness"),
    ("scripts/eval_newsfeed_serving.py",),
]


def code_state() -> dict:
    from src.moderation.evaluate import git_info

    return git_info()


def vihos_available() -> bool:
    from src.common.config import load_config

    cfg = load_config("data")["vihos"]
    return all((ROOT / cfg["root"] / f).exists() for f in cfg["files"])


def cmd_results(a: argparse.Namespace) -> int:
    """Tái tạo mọi kết quả chạy được trên máy. Mặc định từ chối khi mã chưa commit để mỗi file truy về đúng commit."""
    state = code_state()
    if state["git_dirty"] is not False and not a.allow_dirty:
        print("Từ chối: mã chưa commit sạch (src, scripts, configs, tasks.py, requirements) hoặc không có git. "
              "Hãy commit trước, hoặc dùng --allow-dirty (file kết quả sẽ ghi git_dirty).", file=sys.stderr)
        return 2
    if not vihos_available():
        print("Thiếu ViHOS trong data/raw/vihos (xem docs/data_cards/vihos.md).", file=sys.stderr)
        return 3
    steps = ([VOZ_STEP] if a.voz else []) + RESULT_STEPS
    if state["git_dirty"] is False:
        steps = steps + NEWSFEED_STEPS
    else:
        print("Bỏ qua các bước newsfeed: kết quả mô phỏng chỉ ghi từ mã đã commit.")
    for step in steps:
        print(f"== {' '.join(step)}", flush=True)
        code = run(*step)
        if code:
            print(f"Dừng: bước {' '.join(step)} lỗi (mã {code}).", file=sys.stderr)
            return code
    print(f"Xong. Kết quả sinh từ commit {state['git_commit'][:7]}; hãy commit thư mục results/.")
    return 0


def main() -> int:
    from src.common.console import setup_utf8

    setup_utf8()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("install")
    p.add_argument("--train", action="store_true", help="thêm requirements-train.txt")
    p.add_argument("--dev", action="store_true", help="thêm requirements-dev.txt")
    p.add_argument("--service", action="store_true", help="thêm requirements-service.txt")
    p.add_argument("--ui", action="store_true", help="thêm requirements-ui.txt (giao diện duyệt)")
    p.add_argument("--newsfeed", action="store_true", help="thêm requirements-newsfeed.txt (LightGBM)")
    p.add_argument("--report", action="store_true", help="thêm requirements-report.txt (matplotlib)")
    p.set_defaults(fn=cmd_install)
    p = sub.add_parser("serve", help="chạy moderation service ở máy cục bộ")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", default="8000")
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("test")
    p.add_argument("--cov", action="store_true", help="đo coverage (cần requirements-dev.txt)")
    p.add_argument("pytest_args", nargs="*")
    p.set_defaults(fn=cmd_test)
    p = sub.add_parser("retrain", help="train ứng viên từ ViHOS + nhãn phản hồi")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--feedback", nargs="*")
    p.set_defaults(fn=cmd_retrain)
    p = sub.add_parser("promote", help="so sánh và chuyển ứng viên thành bản đang dùng")
    p.add_argument("bundle_id", nargs="?")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--rollback", action="store_true")
    p.add_argument("--allow-demo", action="store_true")
    p.set_defaults(fn=cmd_promote)
    p = sub.add_parser("promote-feed", help="xem/kích hoạt mô hình newsfeed live (G4)")
    p.add_argument("bundle_id", nargs="?")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--rollback", action="store_true")
    p.add_argument("--registry", default=None)
    p.set_defaults(fn=cmd_promote_feed)
    p = sub.add_parser("ui", help="giao diện duyệt cho moderator (chỉ máy cục bộ)")
    p.add_argument("--port", default="8501")
    p.set_defaults(fn=cmd_ui)
    p = sub.add_parser("ui-feed", help="giao diện demo gợi ý bảng tin (dữ liệu MÔ PHỎNG, chỉ máy cục bộ)")
    p.add_argument("--port", default="8502")
    p.set_defaults(fn=cmd_ui_feed)
    p = sub.add_parser("serve-rec", help="chạy recommendation service (dữ liệu MÔ PHỎNG) ở máy cục bộ")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", default="8100")
    p.set_defaults(fn=cmd_serve_rec)
    p = sub.add_parser("pilot", help="chạy moderation + live feed + gateway trên 127.0.0.1")
    p.add_argument("--mod-port", default="8000")
    p.add_argument("--feed-port", default="8100")
    p.add_argument("--gateway-port", default="8200")
    p.set_defaults(fn=cmd_pilot)
    sub.add_parser("report", help="bảng và biểu đồ báo cáo từ results/").set_defaults(fn=cmd_report)
    p = sub.add_parser("label", help="giao diện gán nhãn vàng (chỉ máy cục bộ)")
    p.add_argument("--annotator", required=True, choices=["a", "b", "final"])
    p.add_argument("--port", default="8601")
    p.set_defaults(fn=cmd_label)
    p = sub.add_parser("merge-gold", help="ghép bảng của hai người gán")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_merge_gold)
    p = sub.add_parser("redact", help="che văn bản cá nhân của case đã đóng quá N ngày")
    p.add_argument("--db")
    p.add_argument("--days", type=float)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--enable", action="store_true")
    p.set_defaults(fn=cmd_redact)
    sub.add_parser("smoke").set_defaults(fn=cmd_smoke)
    sub.add_parser("lint").set_defaults(fn=cmd_lint)
    sub.add_parser("clean").set_defaults(fn=cmd_clean)
    p = sub.add_parser("results", help="tái tạo mọi results/ từ mã đã commit")
    p.add_argument("--voz", action="store_true", help="chạy thêm phân tích VOZ (chậm, cần data/raw/voz_hsd)")
    p.add_argument("--allow-dirty", action="store_true")
    p.set_defaults(fn=cmd_results)
    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
