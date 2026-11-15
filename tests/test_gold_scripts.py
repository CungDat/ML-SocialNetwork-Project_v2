"""Script test vàng chạy qua main(argv) trên file tạm; không chạm data/gold hay results/."""
import importlib.util
import json

import pandas as pd
import pytest

from src.common.config import ROOT, load_config

CFG = load_config("gold")


def script(name):
    spec = importlib.util.spec_from_file_location(f"scripts_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_source(path, n=40):
    pd.DataFrame({"text": [f"bình luận số {i} hoàn toàn khác nhau {i * 11}" for i in range(n)],
                  "user": [f"u{i}" for i in range(n)]}).to_csv(path, index=False, encoding="utf-8")


def test_make_template_writes_file_refuses_overwrite_and_force_overrides(tmp_path, capsys):
    mk = script("make_gold_template")
    s, out = tmp_path / "src.csv", tmp_path / "to_label.csv"
    write_source(s)
    assert mk.main(["--source", str(s), "--n", "10", "--out", str(out), "--no-vihos-check"]) == 0
    df = pd.read_csv(out, encoding="utf-8", dtype=str, keep_default_na=False)
    assert len(df) == 10 and "user" not in df.columns
    df.loc[0, "label_a"] = "CLEAN"  # người dùng đã bắt đầu gán nhãn
    df.to_csv(out, index=False, encoding="utf-8")
    assert mk.main(["--source", str(s), "--n", "10", "--out", str(out), "--no-vihos-check"]) == 2  # không ghi đè
    assert pd.read_csv(out, encoding="utf-8", dtype=str, keep_default_na=False).loc[0, "label_a"] == "CLEAN"
    assert mk.main(["--source", str(s), "--n", "5", "--out", str(out), "--no-vihos-check", "--force"]) == 0
    assert len(pd.read_csv(out, encoding="utf-8")) == 5


def test_make_template_fails_when_nothing_is_left(tmp_path):
    mk = script("make_gold_template")
    s = tmp_path / "s.csv"
    pd.DataFrame({"text": ["", "  "]}).to_csv(s, index=False, encoding="utf-8")
    assert mk.main(["--source", str(s), "--out", str(tmp_path / "o.csv"), "--no-vihos-check"]) == 3


def labeled(tmp_path, agree=True):
    p = tmp_path / "labeled.csv"
    n_per = 10
    a = ["CLEAN"] * n_per + ["OFFENSIVE"] * n_per + ["HATE"] * n_per
    b = list(a)
    if not agree:
        b = ["HATE" if x == "CLEAN" else "CLEAN" for x in a]  # bất đồng toàn bộ -> kappa rất thấp
    pd.DataFrame({"id": [f"g_{i}" for i in range(30)], "text": [f"câu cần gán số {i} nội dung {i * 13}" for i in range(30)],
                  "label_a": a, "label_b": b, "ambiguous_a": "", "ambiguous_b": "", "final_label": "", "notes": ""}
                 ).to_csv(p, index=False, encoding="utf-8")
    return p


def test_kappa_script_exit_codes(tmp_path, capsys):
    kp = script("kappa")
    assert kp.main(["--file", str(labeled(tmp_path)), "--no-report"]) == 0
    out = capsys.readouterr().out
    assert '"kappa_3class": 1.0' in out
    assert kp.main(["--file", str(labeled(tmp_path, agree=False)), "--no-report"]) == 2


def test_kappa_script_rejects_unlabeled_file(tmp_path):
    kp = script("kappa")
    p = tmp_path / "blank.csv"
    pd.DataFrame({"id": ["a"], "text": ["x"], "label_a": [""], "label_b": [""]}).to_csv(p, index=False, encoding="utf-8")
    with pytest.raises(ValueError, match="chưa có nhãn"):
        kp.main(["--file", str(p), "--no-report"])


def test_split_script_writes_dev_test_and_blocks_low_kappa_and_overwrite(tmp_path):
    sp = script("split_gold")
    f = labeled(tmp_path)
    dev, test = tmp_path / "dev.csv", tmp_path / "test.csv"
    assert sp.main(["--file", str(f), "--out-dev", str(dev), "--out-test", str(test), "--no-report"]) == 0
    d, t = pd.read_csv(dev, encoding="utf-8"), pd.read_csv(test, encoding="utf-8")
    assert len(d) == len(t) == 15 and set(d["id"]).isdisjoint(t["id"]) and list(d.columns) == ["id", "text", "label"]
    assert sp.main(["--file", str(f), "--out-dev", str(dev), "--out-test", str(test), "--no-report"]) == 2  # không ghi đè
    bad = labeled(tmp_path, agree=False)
    assert sp.main(["--file", str(bad), "--out-dev", str(tmp_path / "d2.csv"), "--out-test", str(tmp_path / "t2.csv"),
                    "--no-report"]) == 2
    assert not (tmp_path / "d2.csv").exists()  # kappa thấp thì không chia gold


def test_gold_dir_is_gitignored_and_config_is_consistent():
    assert "data/gold/" in (ROOT / ".gitignore").read_text(encoding="utf-8")
    policy = load_config("policy")
    assert CFG["labels"] == policy["labels"] and set(CFG["toxic_labels"]) == set(policy["labels"]) - {policy["neutral_label"]}
    assert 0 < CFG["dev_fraction"] < 1 and 0 < CFG["kappa_min"] <= 1
    assert set(CFG["columns"]) >= {"id", "text", "label_a", "label_b", "final"}
    assert json.dumps(CFG)  # đọc được
