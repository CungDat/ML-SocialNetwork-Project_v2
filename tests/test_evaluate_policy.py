import json

import numpy as np
import pytest

from src.common.config import ROOT
from src.moderation.evaluate import (
    classification_metrics,
    expected_calibration_error,
    write_report,
)
from src.moderation.policy import load_policy, validate_policy


def test_ece_perfect_and_overconfident():
    y = np.array([0, 1, 0, 1])
    perfect = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    assert expected_calibration_error(perfect, y) == pytest.approx(0.0)
    wrong = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert expected_calibration_error(wrong, y) == pytest.approx(1.0)


def test_metrics_values():
    y = [0, 0, 1, 1]
    p = [0, 1, 1, 1]
    m = classification_metrics(y, p, [0, 1], ["CLEAN", "TOXIC"])
    assert m["accuracy"] == 0.75
    assert m["per_class"]["TOXIC"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["TOXIC"]["recall"] == 1.0


def test_write_report_routes_synthetic_to_smoke():
    p = write_report("pytest_tmp", {"x": 1}, {"dataset": "d", "split": "test", "synthetic": True})
    try:
        assert p.parent == ROOT / "results" / "smoke"
        assert json.loads(p.read_text(encoding="utf-8"))["meta"]["reportable"] is False
    finally:
        p.unlink()


def test_write_report_requires_provenance():
    with pytest.raises(ValueError):
        write_report("bad", {}, {"dataset": "d"})


def test_default_policy_valid():
    load_policy()


def test_policy_rejects_action_on_clean():
    p = load_policy()
    p["ladder"]["CLEAN"]["high"] = "REMOVE"
    with pytest.raises(ValueError):
        validate_policy(p)


def test_policy_rejects_decreasing_severity():
    p = load_policy()
    p["ladder"]["HATE"] = {"low": "REMOVE", "mid": "ALLOW", "high": "REMOVE"}
    with pytest.raises(ValueError):
        validate_policy(p)
