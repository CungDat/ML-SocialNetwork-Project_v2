"""Công cụ test vàng (Slice 1.4): kappa, chốt nhãn, tách dev/test, tạo mẫu. Dữ liệu giả trong bộ nhớ, không phải nhãn thật."""
import pandas as pd
import pytest

from src.common.config import load_config
from src.moderation.annotation import (
    agreement_report,
    build_template,
    check_labels,
    cohen_kappa,
    finalize_labels,
    split_gold,
    text_id,
)

CFG = load_config("gold")
LABELS = CFG["labels"]
C = CFG["columns"]


def frame(a, b, final=None, amb_a=None, amb_b=None):
    n = len(a)
    d = {C["id"]: [f"g_{i}" for i in range(n)], C["text"]: [f"câu số {i} nội dung riêng biệt {i * 7}" for i in range(n)],
         C["label_a"]: a, C["label_b"]: b}
    if final is not None:
        d[C["final"]] = final
    if amb_a is not None:
        d[C["ambiguous_a"]], d[C["ambiguous_b"]] = amb_a, amb_b
    return pd.DataFrame(d)


# ------------------------------------------------------------------ cohen_kappa
def test_kappa_known_two_class_example():
    # ma trận [[20,5],[10,15]]: po=0,7; pe=0,5*0,6+0,5*0,4=0,5 -> kappa=0,4
    a = ["A"] * 25 + ["B"] * 25
    b = ["A"] * 20 + ["B"] * 5 + ["A"] * 10 + ["B"] * 15
    r = cohen_kappa(a, b, ["A", "B"])
    assert r["kappa"] == pytest.approx(0.4) and r["observed_agreement"] == pytest.approx(0.7)
    assert r["expected_agreement"] == pytest.approx(0.5) and r["confusion"] == [[20, 5], [10, 15]]


def test_kappa_perfect_chance_and_systematic_disagreement():
    x = ["A", "B", "C"] * 10
    assert cohen_kappa(x, x, ["A", "B", "C"])["kappa"] == pytest.approx(1.0)
    shifted = x[1:] + x[:1]
    assert cohen_kappa(x, shifted, ["A", "B", "C"])["kappa"] < 0  # đồng thuận tệ hơn ngẫu nhiên
    a = ["A", "A", "B", "B"] * 25
    b = ["A", "B", "A", "B"] * 25
    assert cohen_kappa(a, b, ["A", "B"])["kappa"] == pytest.approx(0.0, abs=1e-9)


def test_kappa_is_undefined_not_one_when_both_use_a_single_same_label():
    assert cohen_kappa(["A"] * 5, ["A"] * 5, ["A", "B"])["kappa"] is None


def test_kappa_is_symmetric_and_rejects_bad_input():
    a, b = ["A", "A", "B", "C", "C", "B"], ["A", "B", "B", "C", "A", "B"]
    assert cohen_kappa(a, b, ["A", "B", "C"])["kappa"] == pytest.approx(cohen_kappa(b, a, ["A", "B", "C"])["kappa"])
    with pytest.raises(ValueError):
        cohen_kappa(["A"], ["A", "B"], ["A", "B"])
    with pytest.raises(ValueError):
        cohen_kappa([], [], ["A"])


# ------------------------------------------------------------------ check_labels
def test_check_labels_normalizes_and_rejects_missing_or_unknown():
    assert check_labels([" clean ", "Hate"], LABELS, "x") == ["CLEAN", "HATE"]
    with pytest.raises(ValueError, match="chưa có nhãn"):
        check_labels(["CLEAN", "", None], LABELS, "label_a")
    with pytest.raises(ValueError, match="không hợp lệ"):
        check_labels(["CLEAN", "TOXIC"], LABELS, "label_a")


# ------------------------------------------------------------------ agreement_report
def test_agreement_report_fields_and_threshold_boundary():
    a = ["CLEAN"] * 6 + ["OFFENSIVE"] * 3 + ["HATE"] * 1
    b = ["CLEAN"] * 6 + ["OFFENSIVE"] * 2 + ["HATE"] * 2
    r = agreement_report(frame(a, b), CFG)
    assert r["n"] == 10 and r["n_disagreements"] == 1 and r["disagreement_ids"] == ["g_8"]
    assert r["label_counts_a"] == {"CLEAN": 6, "OFFENSIVE": 3, "HATE": 1}
    assert r["kappa_binary_toxic_vs_clean"] == pytest.approx(1.0)  # OFFENSIVE vs HATE là cùng toxic
    assert r["kappa_3class"] < 1.0 and r["ambiguous_rate"] is None
    assert r["meets_kappa_min"] == (r["kappa_3class"] >= CFG["kappa_min"])


def test_threshold_is_inclusive_and_undefined_kappa_never_passes():
    good = frame(["CLEAN"] * 5, ["CLEAN"] * 5)
    assert agreement_report(good, CFG)["kappa_3class"] is None
    assert agreement_report(good, CFG)["meets_kappa_min"] is False
    cfg = {**CFG, "kappa_min": 0.4}
    a = ["CLEAN"] * 25 + ["HATE"] * 25
    b = ["CLEAN"] * 20 + ["HATE"] * 5 + ["CLEAN"] * 10 + ["HATE"] * 15
    assert agreement_report(frame(a, b), cfg)["meets_kappa_min"] is True  # kappa = 0,4 đúng bằng ngưỡng


def test_agreement_report_ambiguous_rate_and_label_errors():
    r = agreement_report(frame(["CLEAN", "HATE"], ["CLEAN", "HATE"], amb_a=["1", ""], amb_b=["", "1"]), CFG)
    assert r["ambiguous_rate"] == 1.0
    with pytest.raises(ValueError, match="chưa có nhãn"):
        agreement_report(frame(["CLEAN", ""], ["CLEAN", "HATE"]), CFG)


# ------------------------------------------------------------------ finalize / split
def test_finalize_prefers_human_decision_then_agreement_and_flags_unresolved():
    df = frame(["CLEAN", "HATE", "CLEAN"], ["CLEAN", "OFFENSIVE", "OFFENSIVE"], final=["", "offensive", ""])
    with pytest.raises(ValueError, match="g_2"):
        finalize_labels(df, CFG)
    df.loc[2, C["final"]] = "HATE"
    out = finalize_labels(df, CFG)
    assert out[C["final"]].tolist() == ["CLEAN", "OFFENSIVE", "HATE"]
    with pytest.raises(ValueError, match="không hợp lệ"):
        finalize_labels(frame(["CLEAN"], ["HATE"], final=["XYZ"]), CFG)


def _balanced(n_per=12):
    labs = ["CLEAN"] * n_per + ["OFFENSIVE"] * n_per + ["HATE"] * n_per
    return frame(labs, labs)


def test_split_is_stratified_disjoint_deterministic_and_exact_columns():
    df = _balanced()
    dev, test = split_gold(df, CFG, seed=7)
    assert list(dev.columns) == ["id", "text", "label"] and len(dev) + len(test) == len(df)
    assert set(dev["id"]).isdisjoint(test["id"])
    for part in (dev, test):
        assert part["label"].value_counts().to_dict() == {"CLEAN": 6, "OFFENSIVE": 6, "HATE": 6}
    dev2, test2 = split_gold(df, CFG, seed=7)
    assert dev["id"].tolist() == dev2["id"].tolist() and test["id"].tolist() == test2["id"].tolist()
    assert dev["id"].tolist() != split_gold(df, CFG, seed=8)[0]["id"].tolist()


def test_split_rejects_duplicate_text_duplicate_id_and_tiny_class():
    df = _balanced()
    dup = df.copy()
    dup.loc[1, C["text"]] = dup.loc[0, C["text"]].upper() + "!!"  # trùng theo khóa chuẩn hóa
    with pytest.raises(ValueError, match="trùng"):
        split_gold(dup, CFG, 1)
    dup_id = df.copy()
    dup_id.loc[1, C["id"]] = dup_id.loc[0, C["id"]]
    with pytest.raises(ValueError, match="id trùng"):
        split_gold(dup_id, CFG, 1)
    tiny = frame(["CLEAN"] * 10 + ["HATE"], ["CLEAN"] * 10 + ["HATE"])
    with pytest.raises(ValueError, match="quá ít"):
        split_gold(tiny, CFG, 1)


def test_split_requires_every_disagreement_to_be_resolved():
    df = frame(["CLEAN"] * 5 + ["HATE"] * 5, ["CLEAN"] * 4 + ["OFFENSIVE"] + ["HATE"] * 5)
    with pytest.raises(ValueError, match="bất đồng chưa có"):
        split_gold(df, CFG, 1)


# ------------------------------------------------------------------ build_template
def src(texts, extra=None):
    d = {"text": texts}
    if extra:
        d.update(extra)
    return pd.DataFrame(d)


def test_template_columns_ids_and_privacy():
    s = src([f"bình luận số {i} khác nhau hoàn toàn {i * 3}" for i in range(30)],
            extra={"user": [f"nguoi_dung_{i}" for i in range(30)]})
    t, st = build_template(s, "text", 10, seed=1, forbidden_keys=set())
    assert list(t.columns) == ["id", "text", "label_a", "label_b", "ambiguous_a", "ambiguous_b", "final_label", "notes"]
    assert "user" not in t.columns and not t["text"].str.contains("nguoi_dung").any()
    assert (t[["label_a", "label_b", "final_label"]] == "").all().all()  # không tự gán nhãn
    assert t["id"].tolist() == [text_id(x) for x in t["text"]] and t["id"].is_unique
    assert st["n_selected"] == 10 and st["n_requested"] == 10


def test_template_is_deterministic_seeded_and_caps_at_available():
    s = src([f"nội dung {i} riêng biệt {i * 5}" for i in range(20)])
    a, _ = build_template(s, "text", 8, 3, set())
    b, _ = build_template(s, "text", 8, 3, set())
    assert a["id"].tolist() == b["id"].tolist() != build_template(s, "text", 8, 4, set())[0]["id"].tolist()
    big, st = build_template(s, "text", 100, 3, set())
    assert len(big) == 20 and st["n_selected"] == 20 and st["n_requested"] == 100


def test_template_drops_empty_duplicates_and_forbidden_overlap():
    from src.data.preprocess import dedup_key, loose_key

    s = src(["Câu giống nhau", "câu giống nhau!!", "", "   ", None, "Câu của ViHOS", "cau cua vihos", "Câu mới riêng"])
    forb = {dedup_key("Câu của ViHOS")}
    forb_loose = {loose_key("Câu của ViHOS")}
    t, st = build_template(s, "text", 10, 1, forb, forb_loose)
    assert set(t["text"]) == {"Câu giống nhau", "Câu mới riêng"}
    assert st["n_after_drop_empty"] == 5 and st["n_after_dedup"] == 4 and st["n_dropped_overlap_with_forbidden"] == 2


def test_template_without_loose_keys_keeps_unaccented_variants_of_forbidden_text():
    from src.data.preprocess import dedup_key

    t, _ = build_template(src(["cau cua vihos", "Câu của ViHOS"]), "text", 5, 1, {dedup_key("Câu của ViHOS")})
    assert t["text"].tolist() == ["cau cua vihos"]


def test_template_missing_text_column_is_a_clear_error():
    with pytest.raises(ValueError, match="cột văn bản"):
        build_template(src(["a b c"]), "khong_co", 1, 1, set())
