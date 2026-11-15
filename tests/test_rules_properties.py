"""Property test cho tầng rule: không bao giờ ném lỗi, vị trí hit hợp lệ, bất biến với kéo dài ký tự."""
import pytest

pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from tests.test_rules import NORM, POLICY, R, make  # noqa: E402

S = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
RS = make([R("r1", "xyz"), R("r2", "cụm giả", label="OFFENSIVE"), R("r3", "xấu", accent_insensitive=True)],
          [{"id": "w", "pattern": "xyz abc", "reason": "r"}])
texts = st.text(max_size=150)


@S
@given(texts)
def test_match_never_raises_and_spans_are_valid(s):
    for h in RS.match(s):
        assert h.label in POLICY["labels"] and h.label != POLICY["neutral_label"]
        assert 0 <= h.span[0] < h.span[1]
        assert h.matched_text.strip() == h.matched_text and h.matched_text


@S
@given(st.integers(1, 6), st.integers(1, 6))
def test_elongation_does_not_change_the_match(a, b):
    text = "nói " + "x" * a + "y" * b + "z hôm nay"
    assert [h.rule_id for h in RS.match(text)] == ["r1"]


@S
@given(texts)
def test_prefixing_neutral_text_never_loses_a_hit(s):
    base = {(h.rule_id, h.matched_text) for h in RS.match(s)}
    # thêm một từ vô hại đứng riêng phía trước không làm mất hit (chỉ có thể thêm do nối chữ cái đơn)
    more = {(h.rule_id, h.matched_text) for h in RS.match("qwertyuiop " + s)}
    assert base <= more
