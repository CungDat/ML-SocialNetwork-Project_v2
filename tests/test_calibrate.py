"""Temperature scaling (Slice 2.2): khôi phục T đã biết, bất biến xếp hạng, biên và độ ổn định số học."""
import importlib.util
import json

import numpy as np
import pytest

from src.common.config import ROOT, load_config
from src.moderation.calibrate import (
    TemperatureScaler,
    brier,
    calibration_metrics,
    ece_positive_class,
    nll,
    probs_to_logits,
    reliability_bins,
    sigmoid,
)


def _data(t_true: float, n: int = 20000, scale: float = 3.0, seed: int = 0):
    """Logit mô hình z; xác suất thật = sigmoid(z / t_true). t_true>1: mô hình quá tự tin."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, scale, n)
    y = (rng.random(n) < sigmoid(z / t_true)).astype(int)
    return z, y


# ------------------------------ khôi phục T -----------------------------------
@pytest.mark.parametrize("t_true,scale", [(2.0, 3.0), (3.0, 4.0), (0.5, 1.0), (1.0, 2.0)])
def test_fit_recovers_known_temperature(t_true, scale):
    z, y = _data(t_true, scale=scale)
    t = TemperatureScaler().fit(z, y).temperature
    assert t == pytest.approx(t_true, rel=0.12)


def test_overconfident_model_gets_t_above_one_and_better_nll_and_ece():
    zv, yv = _data(2.5, seed=1)
    zt, yt = _data(2.5, seed=2)
    m = calibration_metrics(zv, yv, zt, yt)
    assert m["temperature"] > 1.5 and not m["at_bound"]
    b, a = m["test_eval"]["before"], m["test_eval"]["after"]
    assert a["nll"] < b["nll"] and a["brier"] < b["brier"]
    assert a["ece_positive_class"] < b["ece_positive_class"]
    assert a["ece_positive_class"] < 0.03


def test_fitting_on_val_not_test():
    zv, yv = _data(2.0, seed=3)
    zt, yt = _data(2.0, seed=4)
    m = calibration_metrics(zv, yv, zt, yt)
    assert m["n_val"] == len(zv) and m["n_test"] == len(zt)
    # T chỉ phụ thuộc val: đổi test không đổi T
    m2 = calibration_metrics(zv, yv, zt[:500], yt[:500])
    assert m2["temperature"] == pytest.approx(m["temperature"])


# ------------------------------ bất biến --------------------------------------
def test_calibration_preserves_ranking_and_decisions_at_half():
    zv, yv = _data(2.0, seed=5)
    zt, yt = _data(2.0, seed=6)
    m = calibration_metrics(zv, yv, zt, yt)
    b, a = m["test_eval"]["before"], m["test_eval"]["after"]
    assert a["pr_auc"] == pytest.approx(b["pr_auc"], abs=1e-12)
    assert a["accuracy_at_0.5"] == b["accuracy_at_0.5"]
    s = TemperatureScaler().fit(zv, yv)
    assert np.array_equal(np.argsort(s.transform(zt), kind="stable"), np.argsort(zt, kind="stable"))
    assert np.array_equal(s.transform(zt) >= 0.5, zt >= 0)


def test_already_calibrated_data_stays_near_one():
    z, y = _data(1.0, seed=7)
    assert TemperatureScaler().fit(z, y).temperature == pytest.approx(1.0, abs=0.1)


def test_uninformative_logits_hit_upper_bound_and_flag_it():
    rng = np.random.default_rng(0)
    z, y = rng.normal(0, 3, 4000), rng.integers(0, 2, 4000)
    s = TemperatureScaler((0.05, 20.0)).fit(z, y)
    assert s.at_bound and s.temperature == pytest.approx(20.0, rel=0.05)


def test_fit_is_deterministic():
    z, y = _data(2.0, n=2000)
    assert TemperatureScaler().fit(z, y).temperature == TemperatureScaler().fit(z, y).temperature


# ------------------------------ đầu vào xấu -----------------------------------
@pytest.mark.parametrize("z,y,msg", [
    (np.array([0.1, 0.2, 0.3]), np.array([1, 1, 1]), "hai lớp"),
    (np.array([0.1, np.nan, 0.3]), np.array([0, 1, 1]), "hữu hạn"),
    (np.array([0.1, np.inf, 0.3]), np.array([0, 1, 1]), "hữu hạn"),
    (np.array([0.1, 0.2]), np.array([0, 1, 1]), "cùng độ dài"),
    (np.array([[0.1], [0.2]]), np.array([0, 1]), "1 chiều"),
    (np.array([0.1, 0.2, 0.3]), np.array([0, 1, 2]), "0 và 1"),
])
def test_fit_rejects_bad_inputs(z, y, msg):
    with pytest.raises(ValueError, match=msg):
        TemperatureScaler().fit(z, y)


@pytest.mark.parametrize("bounds", [(0.0, 1.0), (-1.0, 2.0), (2.0, 1.0), (1.0, 1.0)])
def test_bounds_must_be_positive_and_ordered(bounds):
    with pytest.raises(ValueError):
        TemperatureScaler(bounds)


# ------------------------------ ổn định số học --------------------------------
def test_extreme_logits_do_not_overflow():
    z = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
    y = np.array([0, 0, 1, 1, 1])
    with np.errstate(over="raise", invalid="raise", divide="raise"):  # underflow về 0 là vô hại
        assert np.all(np.isfinite(sigmoid(z)))
        assert np.isfinite(nll(z, y))
        assert np.all((sigmoid(z) >= 0) & (sigmoid(z) <= 1))


def test_probs_to_logits_clips_and_round_trips():
    out = probs_to_logits(np.array([0.0, 0.5, 1.0]), eps=1e-6)
    assert np.all(np.isfinite(out)) and out[1] == 0.0 and out[0] < -13 and out[2] > 13
    p = np.array([0.01, 0.2, 0.9, 0.999])
    assert np.allclose(sigmoid(probs_to_logits(p)), p, atol=1e-9)


def test_brier_and_nll_known_values():
    assert brier(np.array([1.0, 0.0]), np.array([1, 0])) == 0.0
    assert brier(np.array([0.5, 0.5]), np.array([1, 0])) == 0.25
    assert nll(np.array([0.0, 0.0]), np.array([1, 0])) == pytest.approx(np.log(2))


# --------------------------------- reliability --------------------------------
def test_reliability_bins_counts_edges_and_fractions():
    p = np.array([0.0, 0.05, 0.5, 0.95, 1.0])
    y = np.array([0, 0, 1, 1, 1])
    bins = reliability_bins(p, y, n_bins=10)
    assert sum(b["n"] for b in bins) == 5 and len(bins) == 10
    assert bins[0]["n"] == 2 and bins[-1]["n"] == 2  # p=1.0 vào bin cuối, p=0.0 vào bin đầu
    assert bins[5]["n"] == 1 and bins[5]["frac_positive"] == 1.0
    assert bins[3]["n"] == 0 and bins[3]["mean_p"] is None


def test_reliability_bins_rejects_zero_bins():
    with pytest.raises(ValueError):
        reliability_bins(np.array([0.5]), np.array([1]), n_bins=0)


def test_ece_positive_class_known_value_and_perfect_case():
    p = np.full(10, 0.9)
    y = np.array([1] * 5 + [0] * 5)
    assert ece_positive_class(p, y) == pytest.approx(0.4)
    assert ece_positive_class(np.array([0.25] * 4), np.array([1, 0, 0, 0])) == pytest.approx(0.0)
    assert ece_positive_class(np.array([]), np.array([])) == 0.0


def test_metrics_are_json_serializable_with_required_keys():
    zv, yv = _data(2.0, n=3000, seed=8)
    zt, yt = _data(2.0, n=3000, seed=9)
    m = calibration_metrics(zv, yv, zt, yt, n_bins=5)
    json.dumps(m)
    assert {"temperature", "at_bound", "bounds", "val_fit", "test_eval",
            "reliability_test_before", "reliability_test_after"} <= set(m)
    assert len(m["reliability_test_after"]) == 5
    assert {"nll", "brier", "ece_positive_class", "ece_max_confidence", "pr_auc"} <= set(m["test_eval"]["after"])


# ----------------------------- cấu hình và script -----------------------------
def test_calibration_config_is_valid():
    cfg = load_config("calibration")
    lo, hi = cfg["temperature"]["bounds"]
    assert 0 < lo < 1 < hi
    assert cfg["reliability"]["n_bins"] >= 2 and 0 < cfg["logit_eps"] < 1e-2
    assert cfg["dataset"] == "vihos"
    assert cfg["models"]["tfidf"]["report_name"] != cfg["models"]["phobert"]["report_name"]


def _script():
    spec = importlib.util.spec_from_file_location("scripts_calibrate", ROOT / "scripts" / "calibrate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_reports_missing_phobert_logits_clearly():
    with pytest.raises(FileNotFoundError, match="PhoBERT"):
        _script()._phobert_logits("khong_ton_tai.npz")


def test_script_loads_phobert_logits_file(tmp_path, monkeypatch):
    script = _script()
    ckpt = tmp_path / "ck"
    ckpt.mkdir()
    np.savez(ckpt / "logits.npz", val_logits=np.arange(4.0), val_labels=np.array([0, 1, 0, 1]),
             test_logits=np.arange(3.0), test_labels=np.array([0, 1, 1]))
    real = script.load_config
    monkeypatch.setattr(script, "ROOT", tmp_path)
    monkeypatch.setattr(script, "load_config",
                        lambda n: {"output": {"checkpoint_dir": "ck"}} if n == "phobert" else real(n))
    vz, vy, tz, ty = script._phobert_logits("logits.npz")
    assert len(vz) == len(vy) == 4 and len(tz) == len(ty) == 3


# ----------------------- logit PhoBERT khớp softmax ----------------------------
def test_predict_toxic_logit_matches_softmax_probability():
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    from src.moderation.train_phobert import predict_toxic_logit, predict_toxic_proba

    class Fake(torch.nn.Module):
        def forward(self, x):
            return type("O", (), {"logits": torch.stack([x, -x * 2 + 1], dim=1)})()

    data = [{"x": torch.tensor(float(v)), "labels": torch.tensor(0)} for v in (-2, -0.5, 0, 1, 3)]
    loader = DataLoader(data, batch_size=2)
    logit = predict_toxic_logit(Fake(), loader, torch.device("cpu"))
    prob = predict_toxic_proba(Fake(), loader, torch.device("cpu"))
    assert np.allclose(sigmoid(logit), prob, atol=1e-6)
