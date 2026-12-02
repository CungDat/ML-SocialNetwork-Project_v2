"""Gói mã cho Colab: nội dung an toàn, tự chạy được khi giải nén, giữ truy vết commit; notebook khớp cách dùng."""
import importlib.util
import json
import subprocess
import sys
import zipfile

import pytest

from src.common.config import ROOT


def _script():
    spec = importlib.util.spec_from_file_location("scripts_bundle", ROOT / "scripts" / "make_colab_bundle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    mod = _script()
    monkeypatch.setattr(mod, "git_info", lambda: {"git_commit": "d" * 40, "git_dirty": False})
    out = tmp_path / "bundle.zip"
    assert mod.main(["--out", str(out)]) == 0
    return out


def test_bundle_contains_code_only(bundle):
    names = zipfile.ZipFile(bundle).namelist()
    for needed in ("src/moderation/train_phobert.py", "src/moderation/calibrate.py", "src/data/load_vihos.py",
                   "configs/phobert.yaml", "scripts/calibrate.py", "requirements-train.txt", "PROVENANCE.json"):
        assert needed in names, needed
    bad = [n for n in names if n.startswith(("data/", "models/", "results/", "tests/", "docs/", ".git"))
           or n.endswith((".npz", ".joblib", ".parquet", ".safetensors", ".env", ".pyc"))]
    assert not bad, bad


def test_extracted_bundle_imports_and_reports_bundle_provenance(bundle, tmp_path):
    repo = tmp_path / "repo"
    zipfile.ZipFile(bundle).extractall(repo)
    code = ("import json,src.moderation.train_phobert,src.moderation.calibrate;"
            "from src.moderation.evaluate import git_info;print(json.dumps(git_info()))")
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    info = json.loads(r.stdout.strip().splitlines()[-1])
    assert info == {"git_commit": "d" * 40, "git_dirty": False, "provenance": "bundle"}
    h = subprocess.run([sys.executable, "scripts/calibrate.py", "--help"], cwd=repo, capture_output=True, text=True,
                       timeout=300)
    assert h.returncode == 0, h.stderr[-800:]


def test_refuses_dirty_code_unless_allowed(tmp_path, monkeypatch):
    mod = _script()
    monkeypatch.setattr(mod, "git_info", lambda: {"git_commit": "d" * 40, "git_dirty": True})
    out = tmp_path / "b.zip"
    assert mod.main(["--out", str(out)]) == 2 and not out.exists()
    assert mod.main(["--out", str(out), "--allow-dirty"]) == 0
    assert json.loads(zipfile.ZipFile(out).read("PROVENANCE.json"))["git_dirty"] is True


def test_notebook_supports_bundle_and_calibrates():
    nb = json.loads((ROOT / "notebooks" / "colab_train_phobert.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "/content/colab_bundle.zip" in code and "make_colab_bundle" in text
    assert "REPO_URL = ''" in code and "scripts/calibrate.py phobert" in code
    assert "pytest" not in code  # gói không chứa tests/
    assert "^(transformers|underthesea)==" in code  # không cài đè torch/numpy của Colab
