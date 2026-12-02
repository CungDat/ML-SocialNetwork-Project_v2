"""Truy vết kết quả: git_commit/git_dirty phải phản ánh MÃ đã sinh ra số liệu, không phải bản thân file kết quả."""
import json
import subprocess

import pytest

from src.moderation import evaluate


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for d in ("src", "scripts", "configs", "results", "docs"):
        (tmp_path / d).mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "results" / "r.json").write_text("{}", encoding="utf-8")
    (tmp_path / "docs" / "d.md").write_text("d\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "add", "src", "results", "docs")
    _git(tmp_path, "commit", "-q", "-m", "init")
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    return tmp_path


def test_clean_tree_is_not_dirty_and_has_commit(repo):
    info = evaluate.git_info()
    assert info["git_dirty"] is False and len(info["git_commit"]) == 40


def test_changed_outputs_and_docs_do_not_mark_code_dirty(repo):
    (repo / "results" / "r.json").write_text('{"new": 1}', encoding="utf-8")
    (repo / "results" / "new.json").write_text("{}", encoding="utf-8")
    (repo / "docs" / "d.md").write_text("changed\n", encoding="utf-8")
    assert evaluate.git_info()["git_dirty"] is False


@pytest.mark.parametrize("path", ["src/a.py", "src/new_module.py", "scripts/new.py", "configs/new.yaml", "tasks.py",
                                  "requirements.txt"])
def test_modified_or_untracked_code_marks_dirty(repo, path):
    (repo / path).write_text("changed = True\n", encoding="utf-8")
    assert evaluate.git_info()["git_dirty"] is True


def test_without_git_uses_bundle_provenance_file(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    assert evaluate.git_info() == {"git_commit": "unknown", "git_dirty": None}
    (tmp_path / "PROVENANCE.json").write_text(
        json.dumps({"git_commit": "a" * 40, "git_dirty": False}), encoding="utf-8")
    assert evaluate.git_info() == {"git_commit": "a" * 40, "git_dirty": False, "provenance": "bundle"}
