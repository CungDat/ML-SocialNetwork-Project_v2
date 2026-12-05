"""`python tasks.py results`: tái tạo mọi kết quả chạy được trên máy, theo thứ tự, từ cây mã sạch."""
import argparse

import pytest

import tasks
from src.common.config import ROOT


def args(**kw):
    return argparse.Namespace(**{"voz": False, "allow_dirty": False, **kw})


@pytest.fixture
def calls(monkeypatch):
    log = []
    monkeypatch.setattr(tasks, "run", lambda *a: log.append(a) or 0)
    monkeypatch.setattr(tasks, "code_state", lambda: {"git_commit": "c" * 40, "git_dirty": False})
    monkeypatch.setattr(tasks, "vihos_available", lambda: True)
    return log


def names(log):
    return [a[1] if a[0] == "-m" else a[0] for a in log]


def test_runs_every_step_in_dependency_order(calls):
    assert tasks.cmd_results(args()) == 0
    order = names(calls)
    assert order == ["scripts/build_vihos_splits.py", "src.moderation.train_tfidf", "scripts/calibrate.py",
                     "scripts/rule_evidence.py", "scripts/eval_adversarial.py", "scripts/eval_pipeline.py",
                     "scripts/choose_thresholds.py", "scripts/near_duplicates.py", "scripts/compare.py", *[step[0] for step in tasks.NEWSFEED_STEPS]]
    assert calls[2] == ("scripts/calibrate.py", "tfidf")


def test_voz_analysis_is_optional_and_first(calls):
    assert tasks.cmd_results(args(voz=True)) == 0
    assert names(calls)[0] == "scripts/analyze_voz.py"


def test_refuses_dirty_code_unless_allowed(calls, monkeypatch, capsys):
    monkeypatch.setattr(tasks, "code_state", lambda: {"git_commit": "c" * 40, "git_dirty": True})
    assert tasks.cmd_results(args()) == 2 and calls == []
    assert "commit" in capsys.readouterr().err
    assert tasks.cmd_results(args(allow_dirty=True)) == 0 and calls


def test_refuses_without_git_state_or_data(calls, monkeypatch):
    monkeypatch.setattr(tasks, "code_state", lambda: {"git_commit": "unknown", "git_dirty": None})
    assert tasks.cmd_results(args()) == 2 and calls == []
    monkeypatch.setattr(tasks, "code_state", lambda: {"git_commit": "c" * 40, "git_dirty": False})
    monkeypatch.setattr(tasks, "vihos_available", lambda: False)
    assert tasks.cmd_results(args()) == 3 and calls == []


def test_stops_at_the_first_failing_step(monkeypatch, calls):
    def failing(*a):
        calls.append(a)
        return 1 if "scripts/calibrate.py" in a else 0

    monkeypatch.setattr(tasks, "run", failing)
    assert tasks.cmd_results(args()) == 1
    assert names(calls)[-1] == "scripts/calibrate.py"


def test_every_step_points_to_an_existing_file():
    for step in [tasks.VOZ_STEP, *tasks.RESULT_STEPS, *tasks.NEWSFEED_STEPS]:
        path = step[1].replace(".", "/") + ".py" if step[0] == "-m" else step[0]
        assert (ROOT / path).exists(), step
