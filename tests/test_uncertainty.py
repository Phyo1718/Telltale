import numpy as np
import pytest

from telltale import uncertainty as U
from telltale.io import load_config
from telltale.sim.scenarios import build_run

CFG = load_config("config/bike_sensors.yaml")


def test_conformal_quantile_is_the_finite_sample_rank():
    scores = np.arange(1.0, 101.0)  # 1..100
    assert U.conformal_quantile(scores, 0.1) == 91.0  # ceil(101 * 0.9) = 91st smallest
    assert U.conformal_quantile(np.array([3.0, 1.0]), 0.1) == 3.0  # tiny n: the largest score


def test_coverage_on_held_out_runs_is_close_to_target():
    cal = [build_run(s, CFG)[0::2] for s in range(100, 112)]
    test = [build_run(s, CFG)[0::2] for s in range(140, 150)]
    conf = U.calibrate(cal, CFG)
    cov = U.coverage(test, conf, CFG)["by_key"]
    for key, v in cov.items():
        assert v["coverage"] == pytest.approx(0.9, abs=0.07), key


def test_expected_signal_ignores_the_faulty_channel():
    """A dead front wheel must not change what the front wheel is expected to read."""
    df, _, _ = build_run(5, CFG, plan=[])
    dead = df.copy()
    dead["v_front"] = 0.0
    assert np.allclose(U.expected(dead, CFG, "v_front"), U.expected(df, CFG, "v_front"))


def test_band_is_centred_on_expected_and_thinned():
    df, _, _ = build_run(5, CFG, plan=[])
    conf = {"alpha": 0.1, "q": {k: 0.5 for k in U.KEYS}}
    b = U.band(df, CFG, "v_front", conf, 40.0, 44.0)
    assert len(b["t"]) <= CFG["uncertainty"]["max_points"] + 1
    assert all(lo < m < hi for lo, m, hi in zip(b["lo"], b["mean"], b["hi"], strict=True))
    assert b["channel"] == "v_front" and b["half_width"] == 0.5


def test_physical_expectation_is_only_defined_while_braking():
    df, _, _ = build_run(5, CFG, plan=[])
    e = U.expected(df, CFG, "brake")
    assert e.isna().any() and e.notna().any()
    assert (e.dropna() < 0).all()  # a decel
