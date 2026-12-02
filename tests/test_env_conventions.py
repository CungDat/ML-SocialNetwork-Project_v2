"""Quy ước môi trường (REVIEW F-19, F-20, F-22, F-24): chạy được trên Windows, phiên bản ghim, UTF-8."""
import subprocess
import sys
from pathlib import Path

from src.common.config import ROOT
from src.common.console import setup_utf8


def _req_lines(name: str) -> list[str]:
    text = (ROOT / name).read_text(encoding="utf-8")
    return [l.strip() for l in text.splitlines() if l.strip() and not l.startswith(("#", "-r"))]


def test_requirements_are_pinned():
    for name in ("requirements.txt", "requirements-train.txt", "requirements-dev.txt"):
        lines = _req_lines(name)
        assert lines, name
        assert all("==" in l for l in lines), (name, lines)


def test_torch_declared_with_transformers():
    train = " ".join(_req_lines("requirements-train.txt")).lower()
    assert "transformers" in train and "torch" in train


def test_tasks_py_works_without_make():
    r = subprocess.run([sys.executable, "tasks.py", "lint"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_entrypoints_call_setup_utf8():
    files = list((ROOT / "scripts").glob("*.py")) + list((ROOT / "src/moderation").glob("train_*.py"))
    files.append(ROOT / "tasks.py")
    missing = [f.name for f in files
               if 'if __name__ == "__main__"' in f.read_text(encoding="utf-8")
               and "setup_utf8" not in f.read_text(encoding="utf-8")]
    assert not missing, missing


def test_setup_utf8_is_safe_with_captured_streams(capsys):
    setup_utf8()  # stream của pytest không có reconfigure: không được ném lỗi
    print("Đ ghi được")


def test_gitignore_covers_generated_files():
    g = (ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (".coverage", ".hypothesis/", "data/raw/", "models/"):
        assert pattern in g, pattern
