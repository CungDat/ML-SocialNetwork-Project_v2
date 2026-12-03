"""Slice 5.4-5.5: Recommendation Service trên dữ liệu MÔ PHỎNG: đồng nhất feature online/offline, fallback,
tín hiệu kiểm duyệt, cache, HTTP, đo độ trễ."""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from src.common.config import ROOT, load_config
from src.newsfeed.features import FEATURES, FeatureState, build_features, time_split
from src.newsfeed.simulate import save, simulate

pytest.importorskip("lightgbm", reason="cần requirements-newsfeed.txt")
pytest.importorskip("fastapi", reason="cần requirements-service.txt")
from fastapi.testclient import TestClient  # noqa: E402

from scripts import bench_rank  # noqa: E402
from services.recommendation.app import create_app  # noqa: E402
from services.recommendation.factory import build_service  # noqa: E402
from services.recommendation.service import (  # noqa: E402
    InvalidRequest, RecommendationService, UnknownUser, validate_recommendation_config,
)
from src.newsfeed.ranker import train_ranker  # noqa: E402

CFG = load_config("newsfeed")
REC = load_config("recommendation")


def small():
    cfg = copy.deepcopy(CFG)
    cfg["sim"].update(n_users=150, n_posts=1500, days=10, mean_friends=8)
    cfg["features"].update(warmup_days=3, val_days=2, test_days=2)
    cfg["ranker"].update(grid={"num_leaves": [7], "learning_rate": [0.1]}, max_rounds=30, early_stopping_rounds=5)
    return cfg


class Model:
    """Mô hình giả: điểm = số click bài đã nhận."""

    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def predict(self, table):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return table["post_clicks"].to_numpy(float)


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


@pytest.fixture(scope="module")
def world():
    cfg = small()
    w = simulate(cfg, 7)
    return cfg, w["observable"], build_features(w["observable"], cfg)


def service(world, model="default", rec=None, as_of=None, clock=None):
    cfg, data, _ = world
    return RecommendationService(data, cfg, rec or copy.deepcopy(REC), Model() if model == "default" else model,
                                 as_of=as_of, clock=clock or Clock())


def busy_user(world, svc):
    for user in range(world[0]["sim"]["n_users"]):
        if len(svc.rank(user)["items"]) >= 4:
            return user
    raise AssertionError("không có người dùng đủ ứng viên")


# --- đồng nhất feature -------------------------------------------------------------

@pytest.mark.parametrize("fraction", [0.4, 0.7, 0.95])
def test_online_features_equal_offline_features_at_the_same_time(world, fraction):
    _, _, table = world
    t = int(table["shown_at"].quantile(fraction, interpolation="nearest"))
    rows = table[table["shown_at"] == t]
    svc = service(world, as_of=t)
    for user, group in rows.groupby("user_id"):
        online = svc.features(int(user), [int(p) for p in group["post_id"]], t)
        pd.testing.assert_frame_equal(online.reset_index(drop=True),
                                      group[list(FEATURES)].reset_index(drop=True), check_dtype=False)


def test_state_class_is_the_one_used_offline():
    import inspect

    from src.newsfeed import features

    assert "FeatureState(" in inspect.getsource(features.build_features)
    assert FeatureState.__name__ in inspect.getsource(__import__(
        "services.recommendation.service", fromlist=["x"]))


def test_nothing_after_the_load_time_is_visible(world):
    cfg, data, table = world
    t = int(table["shown_at"].median())
    truncated = {**data, "impressions": data["impressions"].query("shown_at < @t"),
                 "events": data["events"].query("at < @t")}
    full, cut = service(world, as_of=t), service((cfg, truncated, table), as_of=t)
    user = busy_user(world, full)
    assert full.rank(user)["items"] == cut.rank(user)["items"]


# --- ứng viên ------------------------------------------------------------------------

def test_generated_candidates_are_fresh_unseen_and_not_own(world):
    cfg, data, _ = world
    t = int(data["impressions"]["shown_at"].quantile(0.8))
    svc = service(world, as_of=t, rec={**copy.deepcopy(REC), "max_limit": 100000, "default_limit": 100000})
    user = busy_user(world, svc)
    ids = [i["post_id"] for i in svc.rank(user)["items"]]
    posts = data["posts"].set_index("post_id").loc[ids]
    assert (posts["created_at"] < t).all() and ((t - posts["created_at"]) <= cfg["sim"]["max_post_age_h"] * 3600).all()
    assert (posts["author_id"] != user).all()
    seen = set(data["impressions"].query("user_id == @user and shown_at < @t")["post_id"])
    assert not seen & set(ids) and len(set(ids)) == len(ids)


# --- xếp hạng, kiểm duyệt, fallback -----------------------------------------------------

def test_rank_orders_by_score_and_respects_limit(world):
    svc = service(world)
    user = busy_user(world, svc)
    r = svc.rank(user, limit=3)
    scores = [i["score"] for i in r["items"]]
    assert len(scores) == 3 and scores == sorted(scores, reverse=True)
    assert r["degraded"] is False and r["simulated"] is True and r["as_of"] == svc.as_of


def test_moderation_actions_remove_or_demote(world):
    rec = copy.deepcopy(REC)
    rec["demote_penalty"] = 10**6
    svc = service(world, rec=rec)
    user = busy_user(world, svc)
    top = [i["post_id"] for i in svc.rank(user)["items"]][:4]
    cands = [{"post_id": top[0], "moderation_action": "REMOVE"}, {"post_id": top[1], "moderation_action": "REVIEW"},
             {"post_id": top[2], "moderation_action": "DEMOTE"}, {"post_id": top[3], "moderation_action": "LABEL"}]
    r = svc.rank(user, candidates=cands)
    assert [i["post_id"] for i in r["items"]] == [top[3], top[2]]
    assert r["items"][1]["demoted"] is True and r["n_removed_by_moderation"] == 2


@pytest.mark.parametrize("model", [None, Model(fail=True)])
def test_fallback_is_newest_first_and_still_applies_moderation(world, model):
    svc = service(world, model=model)
    user = busy_user(world, service(world))
    ids = [i["post_id"] for i in service(world).rank(user)["items"]][:4]
    posts = world[1]["posts"].set_index("post_id")
    newest = sorted(ids, key=lambda p: -posts.loc[p, "created_at"])
    r = svc.rank(user, candidates=[{"post_id": p} for p in ids])
    assert r["degraded"] is True and [i["post_id"] for i in r["items"]] == newest
    flagged = [{"post_id": newest[0], "moderation_action": "DEMOTE"},
               {"post_id": newest[1], "moderation_action": "REMOVE"}, {"post_id": newest[2]}]
    assert [i["post_id"] for i in svc.rank(user, candidates=flagged)["items"]] == [newest[2], newest[0]]


def test_non_finite_model_output_is_a_failure(world):
    class Bad(Model):
        def predict(self, table):
            return np.full(len(table), np.nan)

    svc = service(world, model=Bad())
    assert svc.rank(busy_user(world, service(world)))["degraded"] is True


@pytest.mark.parametrize("kwargs", [
    {"limit": 0}, {"limit": 10**9}, {"now": 0}, {"candidates": []},
    {"candidates": [{"post_id": -1}]}, {"candidates": [{"post_id": 10**9}]},
    {"candidates": [{"post_id": 0, "moderation_action": "NOPE"}]}, {"candidates": [{"post_id": 0}, {"post_id": 0}]},
])
def test_invalid_requests(world, kwargs):
    with pytest.raises(InvalidRequest):
        service(world).rank(0, **kwargs)


def test_unknown_user_and_post_from_the_future(world):
    cfg, data, _ = world
    with pytest.raises(UnknownUser):
        service(world).rank(10**9)
    t = int(data["posts"]["created_at"].quantile(0.5))
    future = int(data["posts"].query("created_at > @t")["post_id"].iloc[0])
    with pytest.raises(InvalidRequest):
        service(world, as_of=t).rank(0, candidates=[{"post_id": future}])


# --- cache ------------------------------------------------------------------------------

def test_cache_expires_and_never_keeps_degraded_answers(world):
    clock, model = Clock(), Model()
    svc = service(world, model=model, clock=clock)
    user = busy_user(world, service(world))
    first, second = svc.rank(user), svc.rank(user)
    assert (first["cached"], second["cached"], model.calls) == (False, True, 1) and first["items"] == second["items"]
    clock.t += REC["cache_ttl_s"] + 1
    assert svc.rank(user)["cached"] is False and model.calls == 2
    model.fail = True
    clock.t += REC["cache_ttl_s"] + 1
    assert svc.rank(user)["degraded"]
    model.fail = False
    assert svc.rank(user)["degraded"] is False


def test_cache_is_bounded(world):
    rec = {**copy.deepcopy(REC), "cache_max_entries": 2}
    svc = service(world, rec=rec)
    for limit in (1, 2, 3, 4):
        svc.rank(0, limit=limit)
    assert len(svc._cache) <= 2


@pytest.mark.parametrize("patch", [
    {"demote_penalty": -1}, {"cache_ttl_s": -1}, {"default_limit": 0}, {"max_limit": 1, "default_limit": 5},
    {"exclude_actions": ["NOPE"]}, {"demote_actions": ["REMOVE"]},
])
def test_invalid_config(patch):
    from src.moderation.policy import load_policy

    validate_recommendation_config(REC, load_policy())
    with pytest.raises(ValueError):
        validate_recommendation_config({**REC, **patch}, load_policy())


# --- nạp từ đĩa + HTTP ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def on_disk(tmp_path_factory):
    cfg = small()
    d = tmp_path_factory.mktemp("nf")
    w = simulate(cfg, 7)
    manifest = save(w, d, cfg, 7)
    splits, _ = time_split(build_features(w["observable"], cfg), cfg)
    r = train_ranker(splits["train"], splits["val"], cfg, 7)
    (d / "models").mkdir()
    (d / "models" / "ranker.txt").write_bytes(r.model.model_to_string().encode("utf-8"))
    (d / "models" / "ranker.json").write_bytes(json.dumps(
        {"synthetic": True, "features": list(FEATURES), "source_sha256": manifest["sha256"]}).encode("utf-8"))
    return cfg, d


def test_factory_loads_data_and_model(on_disk):
    cfg, d = on_disk
    svc = build_service(data_dir=d, newsfeed_cfg=cfg)
    assert svc.health() == {"status": "ok", "model": "ok", "simulated": True, "as_of": svc.as_of}
    assert svc.rank(0)["degraded"] is False


@pytest.mark.parametrize("damage", ["missing", "other_data", "garbage"])
def test_factory_falls_back_when_the_model_does_not_fit(on_disk, tmp_path, damage):
    import shutil

    cfg, d = on_disk
    shutil.copytree(d, tmp_path / "d")
    folder = tmp_path / "d" / "models"
    if damage == "missing":
        (folder / "ranker.txt").unlink()
    elif damage == "garbage":
        (folder / "ranker.txt").write_text("not a model", encoding="utf-8")
    else:
        meta = json.loads((folder / "ranker.json").read_text(encoding="utf-8"))
        meta["source_sha256"] = {"posts": "x"}
        (folder / "ranker.json").write_text(json.dumps(meta), encoding="utf-8")
    svc = build_service(data_dir=tmp_path / "d", newsfeed_cfg=cfg)
    assert svc.health()["model"] == "degraded" and svc.rank(0)["degraded"] is True


def test_http_contract(world):
    svc = service(world)
    client = TestClient(create_app(svc))
    user = busy_user(world, service(world))
    r = client.post("/rank", json={"user_id": user, "limit": 3})
    assert r.status_code == 200
    assert set(r.json()) == {"user_id", "items", "degraded", "cached", "as_of", "n_removed_by_moderation", "simulated"}
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/rank", json={"user_id": 10**9}).status_code == 404
    for body in ({}, {"user_id": "1"}, {"user_id": 0, "limit": "3"}, {"user_id": 0, "extra": 1},
                 {"user_id": 0, "candidates": [{"post_id": "0"}]}, {"user_id": 0, "limit": 0}, {"user_id": -1.5}):
        assert client.post("/rank", json=body).status_code == 422, body
    raw = client.post("/rank", content=b'{"user_id": 0, "\\ud800": 1}', headers={"Content-Type": "application/json"})
    assert raw.status_code == 422


# --- đo độ trễ + triển khai -------------------------------------------------------------------

def test_bench_measures_ranking_and_refuses_degraded(world, monkeypatch):
    client = TestClient(create_app(service(world)))
    m = bench_rank.run_bench(client, users=list(range(40)), warmup=5, limit=10)
    assert m["n"] == 40 and set(m["latency_ms"]) == {"min", "mean", "p50", "p95", "p99", "max"}
    with pytest.raises(bench_rank.BenchFailed):
        bench_rank.run_bench(TestClient(create_app(service(world, model=None))), list(range(20)), 0, 10)
    seen = {}
    monkeypatch.setattr(bench_rank, "write_report", lambda n, m, meta: seen.update(name=n, meta=meta))
    bench_rank.report(m, "local", seed=42)
    assert seen["name"] == "latency_rank_local" and seen["meta"]["simulated_report"] is True
    assert seen["meta"]["dataset"] == "newsfeed_sim" and seen["meta"]["synthetic"] is True


def test_compose_keeps_recommendation_optional_and_local():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    rec = services["recommendation"]
    assert rec["profiles"] == ["newsfeed"] and rec["ports"] == ["127.0.0.1:8100:8100"]
    assert "./data/_synthetic_do_not_report/newsfeed:/app/data/_synthetic_do_not_report/newsfeed:ro" in rec["volumes"]
    docker = (ROOT / "services" / "recommendation" / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER app" in docker and "libgomp1" in docker and "COPY . " not in docker
    assert "!requirements-newsfeed.txt" in (ROOT / ".dockerignore").read_text(encoding="utf-8")
