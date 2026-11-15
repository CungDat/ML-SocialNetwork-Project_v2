"""Property test cho temperature scaling."""
import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, assume, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from src.moderation.calibrate import TemperatureScaler, nll, reliability_bins  # noqa: E402

S = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
logits = st.lists(st.floats(-30, 30, allow_nan=False, allow_infinity=False), min_size=6, max_size=80)


@S
@given(logits, st.integers(0, 10_000))
def test_fit_never_worse_than_identity_and_keeps_order(zs, seed):
    z = np.array(zs)
    y = np.random.default_rng(seed).integers(0, 2, len(z))
    assume(len(np.unique(y)) == 2)
    s = TemperatureScaler().fit(z, y)
    assert 0.05 <= s.temperature <= 20.0
    assert nll(s.transform_logits(z), y) <= nll(z, y) + 1e-6  # T=1 nằm trong khoảng tìm, nên không tệ hơn
    p = s.transform(z)
    assert np.all((p >= 0) & (p <= 1))
    assert np.array_equal(np.argsort(z, kind="stable"), np.argsort(p, kind="stable")) or len(set(p)) < len(set(z))


@S
@given(st.lists(st.floats(0, 1), min_size=1, max_size=100), st.integers(1, 20))
def test_reliability_bins_partition_the_samples(ps, n_bins):
    p = np.array(ps)
    y = np.zeros(len(p), dtype=int)
    bins = reliability_bins(p, y, n_bins)
    assert len(bins) == n_bins and sum(b["n"] for b in bins) == len(p)
