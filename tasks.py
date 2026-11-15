"""Lệnh dự án chạy được trên Windows/Colab/Linux (thay cho Makefile).

Dùng: python tasks.py <install|test|smoke|lint|clean> [tùy chọn]
Luôn đặt PYTHONUTF8=1 để print tiếng Việt không sập trên console Windows.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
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
    code = 0
    for f in files:
        code = code or run("-m", "pip", "install", "-r", f)
    return code


def cmd_test(a: argparse.Namespace) -> int:
    extra = ["--cov=src", "--cov-report=term-missing"] if a.cov else []
    return run("-m", "pytest", "-q", *extra, *a.pytest_args)


def cmd_smoke(_: argparse.Namespace) -> int:
    return run("scripts/smoke.py")


def cmd_lint(_: argparse.Namespace) -> int:
    return run("-m", "compileall", "-q", "src", "scripts", "tests", "tasks.py")


def cmd_clean(_: argparse.Namespace) -> int:
    for p in (ROOT / "results" / "smoke").glob("*.json"):
        p.unlink()
    for name in (".pytest_cache", ".hypothesis"):
        shutil.rmtree(ROOT / name, ignore_errors=True)
    cov = ROOT / ".coverage"
    if cov.exists():
        cov.unlink()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("install")
    p.add_argument("--train", action="store_true", help="thêm requirements-train.txt")
    p.add_argument("--dev", action="store_true", help="thêm requirements-dev.txt")
    p.set_defaults(fn=cmd_install)
    p = sub.add_parser("test")
    p.add_argument("--cov", action="store_true", help="đo coverage (cần requirements-dev.txt)")
    p.add_argument("pytest_args", nargs="*")
    p.set_defaults(fn=cmd_test)
    sub.add_parser("smoke").set_defaults(fn=cmd_smoke)
    sub.add_parser("lint").set_defaults(fn=cmd_lint)
    sub.add_parser("clean").set_defaults(fn=cmd_clean)
    args = parser.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
