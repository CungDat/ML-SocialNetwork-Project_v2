"""Tests for Batch 3: /rank explainability, diversity caps, serving eval, demo UI, newsfeed docs."""
from __future__ import annotations

import copy

import lightgbm as lgb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from services.recommendation.app import create_app
from services.recommendation.factory import _Model
from services.recommendation.service import InvalidRequest, RecommendationService
from src.common.config import load_config
from src.newsfeed.features import FEATURES, build_features, time_split
from src.newsfeed.simulate import simulate


def _tiny_world(seed: int = 11):
    cfg = copy.deepcopy(load_config("newsfeed"))
    cfg["sim"].update(n_users=25, n_posts=140, days=12, sessions_per_day=1.2, feed_size=6, mean_friends=4)
    cfg["features"].update(warmup_days=2, val_days=2, test_days=2)
    sim = simulate(cfg, seed=seed)
    return cfg, sim["observable"], sim["latent"]


def _train_tiny_booster(cfg: dict, observable: dict) -> _Model:
    table = build_features(observable, cfg)
    splits, _ = time_split(table, cfg)
    train = splits["train"].sort_values("session_id", kind="mergesort")
    groups = train.groupby("session_id", sort=False).size().to_numpy()
    ds = lgb.Dataset(train[list(FEATURES)], label=train["click"].to_numpy(), group=groups)
    booster = lgb.train(
        {"objective": "lambdarank", "num_leaves": 7, "learning_rate": 0.1,
         "min_data_in_leaf": 5, "verbosity": -1, "seed": 42, "num_threads": 1},
        ds, num_boost_round=12,
    )
    return _Model(booster)


# --- Item 1: /rank explainability ----------------------------------------------

def test_rank_explain_returns_top3_group_reasons_and_observable_facts():
    cfg, obs, _ = _tiny_world()
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    uid = int(obs["users"]["user_id"].iloc[0])

    plain = svc.rank(uid, limit=5)
    assert all("reasons" not in it and "facts" not in it for it in plain["items"])

    explained = svc.rank(uid, limit=5, explain=True)
    assert explained["degraded"] is False
    assert explained["cached"] is False
    assert len(explained["items"]) > 0

    groups_cfg = cfg["robustness"]["ablation_groups"]
    feat_idx = {f: i for i, f in enumerate(FEATURES)}
    post_ids = [it["post_id"] for it in explained["items"]]
    contrib = model.predict_contrib(svc.features(uid, post_ids, svc.as_of))
    assert contrib.shape == (len(post_ids), len(FEATURES) + 1)  # last column is bias

    for row_i, item in enumerate(explained["items"]):
        assert "reasons" in item and "facts" in item
        reasons = item["reasons"]
        assert 1 <= len(reasons) <= 3
        expected = []
        for g, cols in groups_cfg.items():
            total = float(sum(contrib[row_i, feat_idx[c]] for c in cols))
            expected.append((g, total))
        expected.sort(key=lambda x: (-abs(x[1]), x[0]))
        assert [r["group"] for r in reasons] == [g for g, _ in expected[:3]]
        for r, (_, val) in zip(reasons, expected[:3]):
            assert r["contribution"] == pytest.approx(val, abs=1e-6)

        facts = item["facts"]
        pid = item["post_id"]
        assert set(facts) == {"is_friend", "post_age_h", "topic", "author_id", "post_clicks"}
        assert isinstance(facts["is_friend"], bool)
        assert facts["topic"] == int(svc.state.topic_of[pid])
        assert facts["author_id"] == int(svc.state.author_of[pid])
        assert facts["post_age_h"] == pytest.approx((svc.as_of - svc.state.created_of[pid]) / 3600, abs=1e-3)
        assert isinstance(facts["post_clicks"], int) and facts["post_clicks"] >= 0


def test_rank_explain_degraded_has_empty_reasons_and_keeps_facts():
    cfg, obs, _ = _tiny_world()
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model=None)
    uid = int(obs["users"]["user_id"].iloc[0])

    out = svc.rank(uid, limit=4, explain=True)
    assert out["degraded"] is True
    assert len(out["items"]) > 0
    for item in out["items"]:
        assert item["reasons"] == []
        assert set(item["facts"]) == {"is_friend", "post_age_h", "topic", "author_id", "post_clicks"}


def test_rank_cache_separates_explain_true_and_false():
    cfg, obs, _ = _tiny_world()
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    uid = int(obs["users"]["user_id"].iloc[0])

    r1 = svc.rank(uid, limit=3, explain=False)
    assert r1["cached"] is False and "reasons" not in r1["items"][0]

    r2 = svc.rank(uid, limit=3, explain=True)
    assert r2["cached"] is False and "reasons" in r2["items"][0]

    r3 = svc.rank(uid, limit=3, explain=True)
    assert r3["cached"] is True and "reasons" in r3["items"][0]

    r4 = svc.rank(uid, limit=3, explain=False)
    assert r4["cached"] is True and "reasons" not in r4["items"][0]


def test_http_rank_accepts_explain_and_rejects_non_bool():
    cfg, obs, _ = _tiny_world()
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    client = TestClient(create_app(svc))
    uid = int(obs["users"]["user_id"].iloc[0])

    resp = client.post("/rank", json={"user_id": uid, "limit": 3, "explain": True})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["items"]) > 0
    assert "reasons" in body["items"][0] and "facts" in body["items"][0]

    bad = client.post("/rank", json={"user_id": uid, "limit": 3, "explain": "yes"})
    assert bad.status_code == 422

    with pytest.raises(InvalidRequest):
        svc.rank(uid, limit=3, explain=1)  # type: ignore[arg-type]


# --- Item 2: Diversity caps (max_per_author, max_per_topic) --------------------

def test_diversity_config_defaults_to_off():
    cfg = load_config("recommendation")
    assert cfg["diversity"] == {"max_per_author": None, "max_per_topic": None}


def test_diversity_caps_defer_backfill_keep_scores_and_respect_moderation():
    cfg, obs, _ = _tiny_world(seed=17)
    posts = obs["posts"].copy()
    # Pick 6 posts with timestamps < as_of and control their authors/topics via synthetic service state
    uid = int(obs["users"]["user_id"].iloc[0])
    last = int(max(obs["impressions"]["shown_at"].max(), obs["events"]["at"].max()))
    eligible = posts[(posts["created_at"] < last + 1) & (posts["author_id"] != uid)].head(6).copy()
    pids = [int(p) for p in eligible["post_id"].tolist()]
    # Override author & topic for deterministic cap testing:
    # p0, p1, p2: author=100, topic=1
    # p3: author=101, topic=1
    # p4: author=102, topic=2
    # p5: author=103, topic=3 (will be REMOVED by moderation)
    mapping = {
        pids[0]: (100, 1), pids[1]: (100, 1), pids[2]: (100, 1),
        pids[3]: (101, 1), pids[4]: (102, 2), pids[5]: (103, 3),
    }
    score_map = {pids[0]: 10.0, pids[1]: 9.0, pids[2]: 8.0, pids[3]: 7.0, pids[4]: 6.0, pids[5]: 5.0}

    class _FixedModel:
        def predict(self, table):
            # Service passes kept post_ids in order; look up via captured ids
            return np.array([score_map[p] for p in self._last_ids], dtype=float)

    model = _FixedModel()
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    for pid, (auth, top) in mapping.items():
        svc.state.author_of[pid] = auth
        svc.state.topic_of[pid] = top

    orig_features = svc.features

    def _capture_features(u, ids, now):
        model._last_ids = list(ids)
        return orig_features(u, ids, now)

    svc.features = _capture_features  # type: ignore[method-assign]

    cands = [{"post_id": p} for p in pids[:5]] + [{"post_id": pids[5], "moderation_action": "REMOVE"}]

    # Default (off): pure score order, p5 excluded
    off = svc.rank(uid, candidates=cands, limit=4)
    assert [it["post_id"] for it in off["items"]] == pids[:4]
    assert off["n_removed_by_moderation"] == 1

    # max_per_author=1, max_per_topic=2, limit=3 -> picks p0 (100,1), defers p1,p2; picks p3 (101,1); picks p4 (102,2)
    capped = svc.rank(uid, candidates=cands, limit=3, max_per_author=1, max_per_topic=2)
    assert [it["post_id"] for it in capped["items"]] == [pids[0], pids[3], pids[4]]
    assert [it["score"] for it in capped["items"]] == [10.0, 7.0, 6.0]

    # Backfill when limit=5 exceeds cap-passing items (3 pass, 2 deferred: p1, p2), and REMOVED p5 NEVER returns
    backfilled = svc.rank(uid, candidates=cands, limit=5, max_per_author=1, max_per_topic=2)
    assert [it["post_id"] for it in backfilled["items"]] == [pids[0], pids[3], pids[4], pids[1], pids[2]]
    assert pids[5] not in [it["post_id"] for it in backfilled["items"]]
    assert [it["score"] for it in backfilled["items"]] == [10.0, 7.0, 6.0, 9.0, 8.0]

    # Cache separates diversity caps
    cached = svc.rank(uid, candidates=cands, limit=3, max_per_author=1, max_per_topic=2)
    assert cached["cached"] is True
    assert [it["post_id"] for it in cached["items"]] == [pids[0], pids[3], pids[4]]

    # HTTP validation rejects <= 0 or non-int
    client = TestClient(create_app(svc))
    ok = client.post("/rank", json={"user_id": uid, "candidates": cands, "limit": 3,
                                    "max_per_author": 1, "max_per_topic": 2})
    assert ok.status_code == 200
    assert [it["post_id"] for it in ok.json()["items"]] == [pids[0], pids[3], pids[4]]
    assert client.post("/rank", json={"user_id": uid, "max_per_author": 0}).status_code == 422
    assert client.post("/rank", json={"user_id": uid, "max_per_topic": -1}).status_code == 422
    assert client.post("/rank", json={"user_id": uid, "max_per_author": True}).status_code == 422


def test_diversity_preserves_demote_in_degraded_fallback():
    cfg, obs, _ = _tiny_world(seed=19)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model=None)
    uid = int(obs["users"]["user_id"].iloc[0])
    posts = obs["posts"]
    eligible = posts[(posts["created_at"] < svc.as_of) & (posts["author_id"] != uid)].sort_values("created_at")
    pids = [int(p) for p in eligible["post_id"].tail(3).tolist()]  # oldest -> newest
    # Make all 3 same author; newest is DEMOTE
    for p in pids:
        svc.state.author_of[p] = 777
    cands = [
        {"post_id": pids[0]},
        {"post_id": pids[1]},
        {"post_id": pids[2], "moderation_action": "DEMOTE"},
    ]
    out = svc.rank(uid, candidates=cands, limit=3, max_per_author=1)
    assert out["degraded"] is True
    # Normal items (pids[1], pids[0]) before DEMOTE item (pids[2]); pids[1] passes cap, pids[0] deferred before pids[2]
    assert [it["post_id"] for it in out["items"]] == [pids[1], pids[0], pids[2]]
    assert out["items"][-1]["demoted"] is True


# --- Item 3: Serving-scenario evaluation ---------------------------------------

def test_serving_eval_config_valid_and_does_not_revoke_approval():
    from src.newsfeed.evaluate import check_approved
    from src.newsfeed.serving_eval import validate_serving_eval_config

    cfg = load_config("newsfeed")
    validate_serving_eval_config(cfg)
    assert cfg["serving_eval"]["k"] == 10
    assert cfg["serving_eval"]["max_per_author"] == 2
    assert cfg["serving_eval"]["max_per_topic"] == 4
    check_approved(cfg, load_config("base")["seed"])


def test_serving_eval_runs_all_seven_systems_with_paired_bootstrap_ci():
    from src.newsfeed.oracle import oracle_scores
    from src.newsfeed.serving_eval import SYSTEMS_ORDER, evaluate_serving

    cfg, obs, lat = _tiny_world(seed=23)
    cfg["serving_eval"]["bootstrap_samples"] = 200
    model = _train_tiny_booster(cfg, obs)
    res = evaluate_serving(obs, lat, cfg, load_config("recommendation"), model, oracle_scores, seed=23)

    assert tuple(res["systems"].keys()) == SYSTEMS_ORDER
    assert set(SYSTEMS_ORDER) == {
        "random", "newest", "popular", "heuristic", "lambdamart", "lambdamart_diverse", "oracle_reference"
    }
    assert res["n_users_evaluated"] > 0
    assert "mô phỏng" in res["metric_notes"]["mean_simulated_attractiveness"].lower()
    assert "không phải ctr thật" in res["metric_notes"]["mean_simulated_attractiveness"].lower()

    for name, m in res["systems"].items():
        assert 0.0 <= m["mean_simulated_attractiveness"] <= 1.0
        assert m["distinct_authors"] >= 1.0
        assert m["distinct_topics"] >= 1.0
        assert 0.0 <= m["friend_ratio"] <= 1.0
        assert m["mean_post_age_h"] >= 0.0

    # Oracle ceiling must be >= every non-oracle system on mean_simulated_attractiveness
    oracle_val = res["systems"]["oracle_reference"]["mean_simulated_attractiveness"]
    for name in ("random", "newest", "popular", "heuristic", "lambdamart", "lambdamart_diverse"):
        assert oracle_val >= res["systems"][name]["mean_simulated_attractiveness"] - 1e-9

    # Paired bootstrap CI for lambdamart - best_baseline
    assert res["best_baseline"] in ("newest", "popular", "heuristic")
    diff = res["lambdamart_minus_best_baseline"]
    assert diff["ci_low"] <= diff["mean"] <= diff["ci_high"]
    assert diff["n_users"] == res["n_users_evaluated"]


def test_eval_newsfeed_serving_script_writes_simulated_report_in_sandbox(tmp_path, monkeypatch):
    import json
    import scripts.eval_newsfeed_serving as eval_serving
    import src.moderation.evaluate as mod_eval
    import tasks
    from src.newsfeed.simulate import save as save_world

    cfg, obs, lat = _tiny_world(seed=29)
    cfg["serving_eval"]["bootstrap_samples"] = 100
    data_dir = tmp_path / "nf_data"
    manifest = save_world({"observable": obs, "latent": lat}, data_dir, cfg, seed=29)
    model = _train_tiny_booster(cfg, obs)
    # Save ranker in tiny data_dir/models/
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "ranker.txt").write_bytes(model._booster.model_to_string().encode("utf-8"))
    (models_dir / "ranker.json").write_bytes(json.dumps({
        "synthetic": True, "sim_seed": 29, "source_sha256": manifest["sha256"], "features": list(FEATURES),
    }).encode("utf-8"))

    res_dir = tmp_path / "results"
    base = copy.deepcopy(load_config("base"))
    base["paths"].update(
        results=str(res_dir), smoke_results=str(res_dir / "smoke"), simulated_results=str(res_dir / "simulated"),
    )
    real_load = mod_eval.load_config
    monkeypatch.setattr(mod_eval, "load_config", lambda n: base if n == "base" else real_load(n))
    monkeypatch.setattr(mod_eval, "git_info", lambda: {"git_commit": "c" * 40, "git_dirty": False})
    monkeypatch.setattr(eval_serving, "load_cfg", lambda: cfg)
    monkeypatch.setattr(eval_serving, "load_base_seed", lambda: 29)
    # Approve the tiny config in-memory
    from src.newsfeed.evaluate import freeze_hash
    cfg["evaluation"]["approved_sha256"] = freeze_hash(cfg, 29)

    assert eval_serving.main(["--data", str(data_dir)]) == 0
    out_json = res_dir / "simulated" / "newsfeed_serving.json"
    out_md = res_dir / "simulated" / "newsfeed_serving.md"
    assert out_json.exists() and out_md.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["meta"]["synthetic"] is True
    assert payload["meta"]["simulated_report"] is True
    assert "lambdamart_diverse" in payload["metrics"]["systems"]

    # Unapproved config must refuse with exit code 2
    cfg["evaluation"]["approved_sha256"] = None
    assert eval_serving.main(["--data", str(data_dir)]) == 2

    # Wired into tasks.NEWSFEED_STEPS
    assert ("scripts/eval_newsfeed_serving.py",) in tasks.NEWSFEED_STEPS


# --- Item 4: Newsfeed demo UI & ranker="newest" --------------------------------

def test_ranker_newest_vs_model_on_service_and_http():
    cfg, obs, _ = _tiny_world(seed=31)
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    uid = int(obs["users"]["user_id"].iloc[0])

    newest = svc.rank(uid, limit=5, explain=True, ranker="newest")
    assert newest["degraded"] is False
    ages = [it["facts"]["post_age_h"] for it in newest["items"]]
    assert ages == sorted(ages)
    assert all(it["reasons"] == [] for it in newest["items"])

    # Cache must separate ranker="newest" from ranker="model"
    m_res = svc.rank(uid, limit=5, explain=True, ranker="model")
    assert m_res["cached"] is False
    assert m_res["items"][0]["reasons"] != []

    client = TestClient(create_app(svc))
    ok = client.post("/rank", json={"user_id": uid, "limit": 5, "ranker": "newest"})
    assert ok.status_code == 200
    bad = client.post("/rank", json={"user_id": uid, "limit": 5, "ranker": "unknown"})
    assert bad.status_code == 422


def test_newsfeed_ui_client_no_streamlit_and_works_with_testclient():
    import ast
    from src.common.config import ROOT
    from services.newsfeed_ui import client as nf_client

    src_text = (ROOT / "services" / "newsfeed_ui" / "client.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("streamlit") for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("streamlit")

    cfg, obs, _ = _tiny_world(seed=33)
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    http = TestClient(create_app(svc))
    uid = int(obs["users"]["user_id"].iloc[0])

    c = nf_client.NewsfeedClient(http, mod_http=None)
    assert c.health()["simulated"] is True
    r_model = c.rank(uid, limit=4, explain=True, ranker="model")
    r_newest = c.rank(uid, limit=4, explain=True, ranker="newest")
    assert len(r_model["items"]) > 0 and len(r_newest["items"]) > 0

    # Unreachable moderation service raises UiError cleanly
    c_dead_mod = nf_client.make_client("http://127.0.0.1:9", "http://127.0.0.1:9")
    with pytest.raises(nf_client.UiError, match="kết nối"):
        c_dead_mod.moderate_text("xin chào")


def test_newsfeed_ui_apptest_banner_feeds_moderation_and_xss_safety(monkeypatch):
    from src.common.config import ROOT
    from services.newsfeed_ui import client as nf_client

    testing = pytest.importorskip("streamlit.testing.v1", reason="cần requirements-ui.txt")
    cfg, obs, _ = _tiny_world(seed=37)
    model = _train_tiny_booster(cfg, obs)
    svc = RecommendationService(obs, cfg, load_config("recommendation"), model)
    http = TestClient(create_app(svc))

    class _FakeModHttp:
        def request(self, method, url, **kwargs):
            import httpx
            return httpx.Response(200, json={"action": "REMOVE", "label": "OFFENSIVE", "p_toxic": 0.98})

    monkeypatch.setattr(
        nf_client, "make_client",
        lambda rec_url, mod_url="http://127.0.0.1:8000": nf_client.NewsfeedClient(http, _FakeModHttp()),
    )

    app_path = str(ROOT / "services" / "newsfeed_ui" / "app.py")
    at = testing.AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception, at.exception

    # Persistent simulated banner
    warnings_text = "\n".join(str(w.value) for w in at.warning)
    assert "DỮ LIỆU MÔ PHỎNG" in warnings_text

    # Toggle diversity caps
    at.sidebar.checkbox(key="use_diversity").check().run()
    assert not at.exception

    # Moderation impact: select REMOVE on first post and re-rank
    at.selectbox(key="mod_action").select("REMOVE").run()
    at.button(key="btn_rerank_mod").click().run()
    assert not at.exception

    # Hostile user text in moderation box is rendered only via st.text, never markdown/HTML
    hostile = "![x](http://evil.example/p.png) <img src=http://evil.example/a> **bold**"
    at.text_area(key="mod_text").input(hostile).run()
    at.button(key="btn_moderate").click().run()
    assert not at.exception
    assert any(hostile in str(t.value) for t in at.text)
    md_parts = []
    for kind in ("markdown", "caption", "title", "header", "subheader", "info", "success", "warning", "error"):
        md_parts += [str(e.value) for e in getattr(at, kind)]
    assert "evil.example" not in "\n".join(md_parts)

    # Static check: no unsafe HTML/markdown in app.py, and tasks.py has ui-feed bound to 127.0.0.1
    app_src = (ROOT / "services" / "newsfeed_ui" / "app.py").read_text(encoding="utf-8")
    for forbidden in ("unsafe_allow_html", "st.markdown", "st.html"):
        assert forbidden not in app_src
    tasks_src = (ROOT / "tasks.py").read_text(encoding="utf-8")
    assert '"ui-feed"' in tasks_src and "services/newsfeed_ui/app.py" in tasks_src


# --- Item 5: Newsfeed documentation & report rendering -------------------------

def test_newsfeed_template_exists_has_required_sections_and_placeholders():
    import re
    from src.common.config import ROOT

    tpl_path = ROOT / "docs" / "report" / "newsfeed_template.md"
    assert tpl_path.exists()
    text = tpl_path.read_text(encoding="utf-8")

    assert "MÔ PHỎNG" in text
    assert "```mermaid" in text
    assert "ablation" in text.lower() or "đóng góp" in text.lower()
    assert "serving" in text.lower() or "phục vụ" in text.lower()
    assert "rò rỉ" in text.lower()
    assert "kiểm duyệt" in text.lower()
    assert "hạn chế" in text.lower()
    assert "bảo vệ" in text.lower()
    assert "ui-feed" in text

    # Must use render_template placeholders for both robustness and serving eval
    placeholders = re.findall(r"\{\{([^{}]+)\}\}", text)
    assert any(p.startswith("simulated/newsfeed_robustness|") for p in placeholders)
    assert any(p.startswith("simulated/newsfeed_serving|") for p in placeholders)

    # README links to the new template and mentions ui-feed
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/report/newsfeed_template.md" in readme
    assert "ui-feed" in readme


def test_build_report_renders_newsfeed_md_gracefully_when_serving_missing_and_when_present(tmp_path):
    import json
    from scripts import build_report
    from src.common.config import ROOT

    tpl = (ROOT / "docs" / "report" / "newsfeed_template.md").read_text(encoding="utf-8")

    # 1. Missing results directory -> allow_missing=True renders cleanly with visible placeholder, no crash
    empty_res = tmp_path / "empty_results"
    empty_res.mkdir()
    rendered_missing = build_report.render_template(tpl, empty_res, allow_missing=True)
    assert "{{" not in rendered_missing
    assert "chưa có số liệu" in rendered_missing

    # 2. Strict default still raises ValueError on missing file (preserves existing contract)
    with pytest.raises(ValueError):
        build_report.render_template("{{simulated/newsfeed_serving|k|d}}", empty_res)

    # 3. Full build_report.main writes results/report/newsfeed.md even without newsfeed_serving.json
    out_dir = tmp_path / "out_report"
    assert build_report.main(["--results", str(empty_res), "--out", str(out_dir)]) == 0
    nf_out = out_dir / "newsfeed.md"
    assert nf_out.exists()
    assert "{{" not in nf_out.read_text(encoding="utf-8")

    # 4. When newsfeed_serving.json IS present, placeholders are filled with its real values
    sim_dir = empty_res / "simulated"
    sim_dir.mkdir(parents=True, exist_ok=True)
    serving_payload = {
        "meta": {"synthetic": True, "simulated_report": True, "git_commit": "a" * 40},
        "metrics": {
            "k": 10,
            "n_users_evaluated": 50,
            "mean_candidates_per_user": 120.5,
            "diversity_caps": {"max_per_author": 2, "max_per_topic": 4},
            "best_baseline": "heuristic",
            "lambdamart_minus_best_baseline": {"mean": 0.0123, "ci_low": 0.005, "ci_high": 0.020},
            "systems": {
                name: {
                    "mean_simulated_attractiveness": 0.25,
                    "distinct_authors": 8.5,
                    "distinct_topics": 5.0,
                    "friend_ratio": 0.4,
                    "mean_post_age_h": 11.2,
                }
                for name in ("random", "newest", "popular", "heuristic",
                             "lambdamart", "lambdamart_diverse", "oracle_reference")
            },
        },
    }
    (sim_dir / "newsfeed_serving.json").write_text(json.dumps(serving_payload), encoding="utf-8")
    rendered_filled = build_report.render_template(tpl, empty_res, allow_missing=True)
    assert "0.2500" in rendered_filled
    assert "0.0123" in rendered_filled




