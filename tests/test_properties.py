"""Property-based (hypothesis) cho preprocess và split (REVIEW mục 4)."""
import re
import unicodedata

import pandas as pd
import pytest

pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from src.data.preprocess import clean_dataframe, dedup_key, normalize_text, strip_accents  # noqa: E402
from src.data.split import assert_no_leakage, make_splits  # noqa: E402

CFG = {"preprocess": {"min_chars": 2, "max_chars": 2000}}
VN = "aăâeêioôơuưyáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵđ"
SPECIAL = st.sampled_from(VN + VN.upper() + "  .,!?@#:/_-0123456789")
texts = st.text(alphabet=st.one_of(SPECIAL, st.characters(blacklist_categories=("Cs",))), max_size=120)
vn_texts = st.text(alphabet=SPECIAL, max_size=120)
S = settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@S
@given(texts)
def test_normalize_text_is_idempotent(s):
    once = normalize_text(s)
    assert normalize_text(once) == once


@S
@given(texts)
def test_dedup_key_is_form_invariant_and_idempotent(s):
    k = dedup_key(s)
    assert dedup_key(unicodedata.normalize("NFD", s)) == k
    if not k.startswith("~"):  # khóa dự phòng của văn bản emoji/dấu câu không dùng để băm lại
        assert dedup_key(k) == k


@S
@given(vn_texts)
def test_dedup_key_is_case_insensitive_for_vietnamese(s):
    assert dedup_key(s.upper()) == dedup_key(s.lower())


@S
@given(texts)
def test_strip_accents_leaves_no_combining_marks(s):
    assert not any(unicodedata.category(c) == "Mn" for c in strip_accents(s))


@S
@given(texts)
def test_no_letter_run_longer_than_limit(s):
    out = normalize_text(s, {"collapse_repeats_max_run": 2})
    assert not re.search(r"([^\W\d_])\1{2,}", out)


@S
@given(st.lists(st.tuples(texts, st.integers(0, 2)), max_size=60))
def test_clean_dataframe_invariants(rows):
    if not rows:
        return
    df = pd.DataFrame(rows, columns=["text", "label"])
    out, stats = clean_dataframe(df, CFG)  # tự kiểm tra thống kê cộng khớp
    assert len(out) <= len(df)
    assert out["_key"].is_unique
    assert (out["_key"].str.len() > 0).all()
    assert set(out["label"]) <= set(df["label"])
    assert stats["n_output"] == len(out)


@settings(max_examples=40, deadline=None)
@given(st.integers(6, 50), st.integers(6, 50), st.integers(0, 10_000))
def test_make_splits_partition_and_determinism(n0, n1, seed):
    rows = [{"text": f"mẫu {c} số {i} q{i}x", "label": c} for c, n in ((0, n0), (1, n1)) for i in range(n)]
    df, _ = clean_dataframe(pd.DataFrame(rows), CFG)
    a, b = make_splits(df, seed=seed), make_splits(df, seed=seed)
    assert sum(len(v) for v in a.values()) == len(df)
    assert_no_leakage(a)
    assert a["test"]["_key"].tolist() == b["test"]["_key"].tolist()
