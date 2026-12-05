"""Chuẩn bị nguồn gold, giao diện gán nhãn mù cho hai người, ghép và giải quyết bất đồng. Mọi câu ở đây là giả."""
import pandas as pd
import pytest

import scripts.merge_gold as merge_script
import scripts.prepare_gold_source as prepare
from src.common.config import ROOT, load_config
from src.moderation import labeling
from src.moderation.annotation import agreement_report, split_gold

CFG = load_config("gold")
APP = str(ROOT / "scripts" / "label_app.py")


# --- che thông tin cá nhân --------------------------------------------------------

@pytest.mark.parametrize("raw,want", [
    ("gọi 0912 345 678 nhé", "gọi phonetoken nhé"),
    ("zalo +84912345678.", "zalo phonetoken."),
    ("mail a.b-c@vidu.com đi", "mail emailtoken đi"),
    ("xem http://fb.com/nguoi.nao?x=1 nè", "xem urltoken nè"),
    ("Nguyễn Văn Giả buổi nào cũng muộn", "@user buổi nào cũng muộn"),
    ("Đặng Thị Mẫu Thử em cảm ơn", "@user em cảm ơn"),
    ("Mang não đi đâu", "Mang não đi đâu"),
    ("Hà Nội hôm nay mưa", "Hà Nội hôm nay mưa"),
    ("Mai Mình đi học", "Mai Mình đi học"),
    ("Hà Thị Mẫu ơi", "@user ơi"),
    ("mình thấy Hà Nội đẹp", "mình thấy Hà Nội đẹp"),
    ("điểm 9 10 11", "điểm 9 10 11"),
])
def test_masking(raw, want):
    assert prepare.mask(raw) == want


def test_prepare_keeps_only_text_and_never_overwrites(tmp_path, monkeypatch):
    pd.DataFrame({"id": ["1", "2", "3"], "label": ["spam", "ham", "ham"], "text": ["a 0912345678", "", "câu ổn"],
                  "reaction_count": ["1", "2", "3"]}).to_csv(tmp_path / "s.csv", index=False, encoding="utf-8")
    reports = []
    monkeypatch.setattr(prepare, "write_report", lambda n, m, meta: reports.append((n, m, meta)) or tmp_path)
    out = tmp_path / "t.csv"
    argv = ["--source", str(tmp_path / "s.csv"), "--out", str(out), "--name", "gia"]
    assert prepare.main(argv) == 0
    df = pd.read_csv(out, encoding="utf-8")
    assert list(df.columns) == ["text"] and df["text"].tolist() == ["a phonetoken", "câu ổn"]
    [(name, metrics, meta)] = reports
    assert name == "gold_source_gia" and metrics["n_rows"] == 3 and metrics["n_empty"] == 1
    assert metrics["n_masked_rows"] == 1 and "phonetoken" not in str(metrics)
    assert prepare.main(argv) == 2


# --- bảng của từng người -------------------------------------------------------------

def template(tmp_path, n=6):
    df = pd.DataFrame({"id": [f"g_{i}" for i in range(n)], "text": [f"câu số {i}" for i in range(n)]})
    for col in ("label_a", "label_b", "ambiguous_a", "ambiguous_b", "final_label", "notes"):
        df[col] = ""
    path = tmp_path / "to_label.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def fill(path, who, labels):
    sheet = labeling.load_sheet(path, who)
    for item, lab in zip(sheet["id"], labels):
        labeling.record(path, who, item, lab, ambiguous=False, note="")


def test_each_annotator_has_a_separate_blind_sheet_that_resumes(tmp_path):
    p = template(tmp_path)
    labeling.record(p, "a", "g_0", "CLEAN", ambiguous=True, note="lưỡng lự")
    a, b = labeling.load_sheet(p, "a"), labeling.load_sheet(p, "b")
    assert a["label"].tolist()[:2] == ["CLEAN", ""] and (b["label"] == "").all()
    assert list(b.columns) == ["id", "text", "label", "ambiguous", "note"]
    assert labeling.next_unlabeled(a) == 1 and labeling.next_unlabeled(b) == 0
    assert (pd.read_csv(p, dtype=str, keep_default_na=False)["label_a"] == "").all(), "mẫu gốc chưa bị sửa"


@pytest.mark.parametrize("args", [("c", "g_0", "CLEAN"), ("a", "g_99", "CLEAN"), ("a", "g_0", "TOXIC"),
                                  ("../x", "g_0", "CLEAN")])
def test_bad_label_requests(tmp_path, args):
    with pytest.raises(ValueError):
        labeling.record(template(tmp_path), *args, ambiguous=False, note="")


def test_merge_requires_both_complete_and_then_feeds_kappa_and_split(tmp_path):
    p = template(tmp_path, 12)
    fill(p, "a", ["CLEAN"] * 6 + ["OFFENSIVE"] * 5 + ["OFFENSIVE"])
    fill(p, "b", ["CLEAN"] * 6 + ["OFFENSIVE"] * 4 + ["HATE"])
    with pytest.raises(ValueError, match="chưa gán"):
        labeling.merge(p)
    labeling.record(p, "b", "g_11", "HATE", ambiguous=False, note="")
    merged = labeling.merge(p)
    assert merged["label_a"].tolist()[-1] == "OFFENSIVE" and merged["label_b"].tolist()[-1] == "HATE"
    assert labeling.disagreements(merged)["id"].tolist() == ["g_10", "g_11"]
    assert agreement_report(merged, CFG)["n_disagreements"] == 2
    labeling.resolve(p, "g_10", "HATE")
    labeling.resolve(p, "g_11", "HATE")
    done = pd.read_csv(p, encoding="utf-8", dtype=str, keep_default_na=False)
    dev, test = split_gold(done, CFG, 42)
    assert len(dev) + len(test) == 12


def test_merge_does_not_silently_overwrite_decisions(tmp_path):
    p = template(tmp_path, 2)
    for who in "ab":
        fill(p, who, ["CLEAN", "CLEAN"])
    labeling.merge(p)
    with pytest.raises(ValueError, match="đã có nhãn"):
        labeling.merge(p)
    labeling.merge(p, force=True)


def test_sheet_from_another_template_is_refused(tmp_path):
    p = template(tmp_path, 3)
    fill(p, "a", ["CLEAN"] * 3)
    template(tmp_path, 4)  # mẫu bị tạo lại
    with pytest.raises(ValueError, match="không khớp"):
        labeling.load_sheet(p, "a")


def test_merge_command(tmp_path):
    p = template(tmp_path, 4)
    assert merge_script.main(["--file", str(p)]) == 1
    for who in "ab":
        fill(p, who, ["CLEAN", "HATE", "CLEAN", "CLEAN"])
    assert merge_script.main(["--file", str(p)]) == 0


# --- giao diện --------------------------------------------------------------------

testing = pytest.importorskip("streamlit.testing.v1", reason="cần requirements-ui.txt")


def app(monkeypatch, path, who):
    monkeypatch.setenv("GOLD_FILE", str(path))
    monkeypatch.setenv("GOLD_ANNOTATOR", who)
    at = testing.AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def markdownish(at):
    parts = []
    for kind in ("markdown", "caption", "title", "header", "subheader", "info", "success", "warning", "error"):
        parts += [str(e.value) for e in getattr(at, kind)]
    return "\n".join(parts)


def test_app_records_a_label_and_moves_on_without_showing_the_other_annotator(tmp_path, monkeypatch):
    p = template(tmp_path, 3)
    labeling.record(p, "b", "g_0", "HATE", ambiguous=False, note="bí mật của b")
    at = app(monkeypatch, p, "a")
    assert any("câu số 0" in t.value for t in at.text) and "bí mật của b" not in markdownish(at)
    at.button(key="label-OFFENSIVE").click().run()
    assert labeling.load_sheet(p, "a")["label"].tolist() == ["OFFENSIVE", "", ""]
    assert any("câu số 1" in t.value for t in at.text)


def test_app_shows_comment_text_only_as_plain_text(tmp_path, monkeypatch):
    p = template(tmp_path, 1)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    df.loc[0, "text"] = "![x](http://evil.example/a.png) **đậm**"
    df.to_csv(p, index=False, encoding="utf-8")
    at = app(monkeypatch, p, "a")
    assert any("evil.example" in t.value for t in at.text) and "evil.example" not in markdownish(at)


def test_app_resolves_disagreements(tmp_path, monkeypatch):
    p = template(tmp_path, 2)
    fill(p, "a", ["CLEAN", "CLEAN"])
    fill(p, "b", ["CLEAN", "OFFENSIVE"])
    labeling.merge(p)
    at = app(monkeypatch, p, "final")
    at.button(key="label-OFFENSIVE").click().run()
    assert pd.read_csv(p, dtype=str, keep_default_na=False)["final_label"].tolist() == ["", "OFFENSIVE"]
    assert at.success


def test_tool_is_local_and_never_suggests_a_label():
    tasks = (ROOT / "tasks.py").read_text(encoding="utf-8")
    assert '"label"' in tasks and '"merge-gold"' in tasks and '"--server.address", "127.0.0.1"' in tasks
    for path in ("scripts/label_app.py", "src/moderation/labeling.py"):
        source = (ROOT / path).read_text(encoding="utf-8")
        for forbidden in ("load_scorer", "predict", "unsafe_allow_html", "st.markdown"):
            assert forbidden not in source, (path, forbidden)
