"""Slice 4.4: bộ sinh dữ liệu newsfeed MÔ PHỎNG. Mọi thứ ở đây là tổng hợp, không bao giờ là số liệu báo cáo."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.common.config import ROOT, load_config
from src.moderation.evaluate import write_report
from src.newsfeed.simulate import LATENT_TABLES, SCHEMA, save, simulate, validate_config
from scripts import build_newsfeed_data

CFG = load_config("newsfeed")


def small(**sim):
    cfg = copy.deepcopy(CFG)
    cfg["sim"].update(n_users=150, n_posts=1500, days=10, mean_friends=8, **sim)
    return cfg


@pytest.fixture(scope="module")
def world():
    return simulate(small(), seed=7)


def same(a, b, name):
    pd.testing.assert_frame_equal(a[name], b[name])


# --- tái lập + tách biến ẩn ------------------------------------------------------

def test_same_seed_same_data_other_seed_other_data(world):
    again, other = simulate(small(), seed=7), simulate(small(), seed=8)
    for name in world["observable"]:
        same(world["observable"], again["observable"], name)
    for name in world["latent"]:
        same(world["latent"], again["latent"], name)
    assert not world["observable"]["impressions"].equals(other["observable"]["impressions"])


def test_observable_tables_have_exactly_the_documented_columns(world):
    assert set(world["observable"]) == set(SCHEMA) and set(world["latent"]) == set(LATENT_TABLES)
    for name, columns in SCHEMA.items():
        assert list(world["observable"][name].columns) == columns, name


def test_no_latent_quantity_appears_in_observable_tables(world):
    keys = {"user_id", "post_id", "user_a", "user_b", "topic"}  # topic của bài là thứ quan sát được
    hidden = {c for cols in LATENT_TABLES.values() for c in cols} - keys
    assert hidden == {"interest", "quality", "tie"}
    assert not hidden & {c for cols in SCHEMA.values() for c in cols}


def test_exposure_does_not_depend_on_behaviour_parameters(world):
    """Chính sách hiển thị không được biết biến ẩn: đổi trọng số hành vi thì impression y nguyên."""
    cfg = small()
    cfg["behaviour"].update(w_quality=0.0, w_interest=0.0, w_tie=0.0, bias=-0.5)
    changed = simulate(cfg, seed=7)
    for name in ("users", "friendships", "posts", "impressions"):
        same(world["observable"], changed["observable"], name)
    assert not world["observable"]["events"].equals(changed["observable"]["events"])


# --- tính toàn vẹn ---------------------------------------------------------------

def test_impressions_only_show_posts_that_already_exist_and_are_fresh_enough(world):
    o = world["observable"]
    m = o["impressions"].merge(o["posts"], on="post_id", validate="many_to_one")
    age = m["shown_at"] - m["created_at"]
    assert (age > 0).all() and (age <= CFG["sim"]["max_post_age_h"] * 3600).all()
    assert (m["user_id"] != m["author_id"]).all()
    assert not o["impressions"].duplicated(["user_id", "post_id"]).any()


def test_sessions_have_consecutive_positions_and_one_viewer(world):
    imp = world["observable"]["impressions"]
    assert imp["impression_id"].is_unique
    g = imp.groupby("session_id")
    assert (g["user_id"].nunique() == 1).all() and (g["shown_at"].nunique() == 1).all()
    assert all(sorted(p) == list(range(len(p))) for p in g["position"].apply(list))
    assert g.size().max() <= CFG["sim"]["feed_size"]


def test_events_follow_their_impression_and_click_comes_first(world):
    o = world["observable"]
    m = o["events"].merge(o["impressions"], on="impression_id", suffixes=("", "_imp"), validate="many_to_one")
    assert (m["user_id"] == m["user_id_imp"]).all() and (m["post_id"] == m["post_id_imp"]).all()
    assert (m["at"] > m["shown_at"]).all() and set(m["type"]) == {"click", "like", "comment"}
    clicks = m[m["type"] == "click"].set_index("impression_id")["at"]
    other = m[m["type"] != "click"]
    assert other["impression_id"].isin(clicks.index).all()
    assert (other["at"].to_numpy() > clicks.loc[other["impression_id"]].to_numpy()).all()
    assert not o["events"].duplicated(["impression_id", "type"]).any()


def test_friendships_are_undirected_without_self_or_duplicates(world):
    f = world["observable"]["friendships"]
    assert (f["user_a"] < f["user_b"]).all() and not f.duplicated().any()


# --- hành vi đúng như mô tả (tín hiệu có nhưng không tầm thường) --------------------

def labelled(world):
    o, lat = world["observable"], world["latent"]
    m = o["impressions"].merge(o["posts"], on="post_id")
    m["click"] = m["impression_id"].isin(o["events"].query("type == 'click'")["impression_id"])
    m = m.merge(lat["post_quality"], on="post_id").merge(lat["user_interest"], on=["user_id", "topic"])
    return m


def test_click_rate_is_plausible_and_position_biased(world):
    m = labelled(world)
    assert 0.02 < m["click"].mean() < 0.4
    by_pos = m.groupby("position")["click"].mean()
    assert by_pos.loc[0] > 1.5 * by_pos.loc[CFG["sim"]["feed_size"] - 1]


def test_latent_interest_and_quality_drive_clicks_but_not_exposure(world):
    m = labelled(world)
    assert m[m["interest"] > 0.6]["click"].mean() > m[m["interest"] < 0.1]["click"].mean()
    assert m[m["quality"] > 1]["click"].mean() > m[m["quality"] < -1]["click"].mean()
    assert abs(np.corrcoef(m["quality"], m["position"])[0, 1]) < 0.05
    assert m["click"].mean() < 0.5, "nhãn phải nhiễu, không suy được chắc chắn"


# --- cấu hình + ghi file -----------------------------------------------------------

@pytest.mark.parametrize("section,key,value", [
    ("sim", "n_users", 1), ("sim", "n_topics", 1), ("sim", "feed_size", 0), ("sim", "friend_share", 1.5),
    ("sim", "max_post_age_h", 0), ("sim", "days", 1), ("behaviour", "position_decay", -1),
    ("behaviour", "noise_sd", -0.1),
])
def test_invalid_config_is_rejected(section, key, value):
    cfg = copy.deepcopy(CFG)
    cfg[section][key] = value
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_shipped_config_is_valid_and_output_stays_in_the_synthetic_folder():
    validate_config(CFG)
    assert CFG["output_dir"].startswith("data/_synthetic_do_not_report/")
    assert "data/_synthetic_do_not_report/" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()


def test_saved_files_keep_latent_apart_and_manifest_says_synthetic(tmp_path, world):
    manifest = save(world, tmp_path, small(), seed=7)
    assert {p.name for p in tmp_path.glob("*.parquet")} == {f"{n}.parquet" for n in SCHEMA}
    assert {p.name for p in (tmp_path / "latent").glob("*.parquet")} == {f"{n}.parquet" for n in LATENT_TABLES}
    on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert on_disk == manifest and manifest["synthetic"] is True and manifest["seed"] == 7
    assert manifest["rows"]["impressions"] == len(world["observable"]["impressions"])
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "impressions.parquet"),
                                  world["observable"]["impressions"])


def test_write_report_refuses_to_call_simulation_real():
    with pytest.raises(ValueError):
        write_report("x", {}, meta={"dataset": "newsfeed_sim", "split": "all", "synthetic": False})


def test_script_reports_stats_as_synthetic(tmp_path, monkeypatch):
    reports = []
    monkeypatch.setattr(build_newsfeed_data, "write_report",
                        lambda n, m, meta: reports.append((n, m, meta)) or tmp_path)
    monkeypatch.setattr(build_newsfeed_data, "load_sim_config", lambda: small())
    assert build_newsfeed_data.main(["--out", str(tmp_path / "sim")]) == 0
    [(name, metrics, meta)] = reports
    assert name == "newsfeed_sim_stats" and meta["synthetic"] is True and meta["dataset"] == "newsfeed_sim"
    assert metrics["rows"]["impressions"] > 0 and 0 < metrics["click_rate"] < 1
