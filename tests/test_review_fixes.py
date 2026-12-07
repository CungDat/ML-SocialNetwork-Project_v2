"""Các điểm phát hiện khi review đợt 1: trần điểm báo cáo, che dữ liệu cá nhân, token trùng. Dữ liệu giả."""
from __future__ import annotations

import copy
import inspect
import secrets
from pathlib import Path

import pytest

pytest.importorskip("fastapi", reason="cần requirements-service.txt")

from src.common.config import load_config  # noqa: E402
from src.moderation.policy import load_policy  # noqa: E402
from services.moderation.app import create_app  # noqa: E402
from services.moderation.service import validate_service_config  # noqa: E402
from services.moderation.store import Store  # noqa: E402
from tests.test_service_core import FakeScorer, make  # noqa: E402


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def env(tmp_path, p=0.05):
    clock = Clock()
    store = Store(tmp_path / "m.sqlite3", clock=clock)
    return make(tmp_path, FakeScorer(p), store=store), store, clock


def test_mass_reporting_cannot_push_a_clean_case_above_a_confident_hate_case(tmp_path):
    svc, _, _ = env(tmp_path)
    brigaded = svc.moderate("clean", "bài bình thường")["case_id"]
    for i in range(50):
        svc.report_content(brigaded, "báo cáo hàng loạt", f"u{i}")
    svc.scorer.p = 0.99
    hate = svc.moderate("hate", "đồ xyzzy")["case_id"]

    items = svc.queue()["items"]

    assert [c["case_id"] for c in items] == [hate, brigaded]
    assert items[1]["report_count"] == 50  # moderator vẫn thấy số thật


@pytest.mark.parametrize("value", [None, 0, -1, 1.5, True])
def test_report_cap_is_validated(value):
    cfg = copy.deepcopy(load_config("service"))
    cfg["queue"]["report_cap"] = value
    with pytest.raises(ValueError, match="report_cap"):
        validate_service_config(cfg, load_policy())


def test_reopen_threshold_has_no_permissive_default():
    assert inspect.signature(Store.add_report).parameters["reopen_threshold"].default is inspect.Parameter.empty


def redacted_case(tmp_path):
    svc, store, clock = env(tmp_path)
    old = svc.moderate("old", "số điện thoại 0901234567")["case_id"]
    svc.report_content(old, "lý do có email nguoi@vidu.vn", "u0")
    clock.t += 100 * 86400
    fresh = svc.moderate("fresh", "bài mới")["case_id"]
    assert store.redact_closed_cases(older_than_days=30)["redacted"] == 1
    return svc, store, old, fresh


def test_reports_do_not_reopen_a_redacted_case(tmp_path):
    svc, store, old, _ = redacted_case(tmp_path)
    for i in range(1, 6):
        result = svc.report_content(old, "báo lại", f"u{i}")
    assert result["status"] == "closed" and result["report_count"] == 6
    assert svc.queue()["total"] == 0


def test_prevalence_sample_skips_redacted_cases(tmp_path):
    svc, _, _, fresh = redacted_case(tmp_path)
    sample = svc.sample_content(10, seed=1)
    assert sample["population"] == 1
    assert [i["case_id"] for i in sample["items"]] == [fresh]


def test_redaction_leaves_no_trace_of_user_text_in_the_database_files(tmp_path):
    svc, store, old, _ = redacted_case(tmp_path)
    blob = b"".join(p.read_bytes() for p in Path(tmp_path).glob("m.sqlite3*"))
    assert "0901234567".encode() not in blob
    assert "nguoi@vidu.vn".encode() not in blob


def test_redaction_also_covers_appeal_reasons(tmp_path):
    svc, store, clock = env(tmp_path, p=0.96)
    case = svc.moderate("a", "câu bị gỡ")["case_id"]
    svc.review(case, "REMOVE", "OFFENSIVE", "gỡ", "mod")
    appeal = svc.appeal(case, "gọi tôi số 0907654321")
    svc.resolve_appeal(appeal["id"], "upheld", "mod2", "giữ nguyên")
    clock.t += 100 * 86400

    store.redact_closed_cases(older_than_days=30)

    assert store.get_case(case)["appeal"]["reason"] == "[REDACTED]"


def test_identical_moderator_and_backend_tokens_are_refused_when_tokens_are_required(tmp_path):
    svc, _, _ = env(tmp_path)
    token = secrets.token_hex(16)
    with pytest.raises(RuntimeError, match="trùng"):
        create_app(svc, token, backend_token=token, require_tokens=True)
    create_app(svc, token, backend_token=secrets.token_hex(16), require_tokens=True)
