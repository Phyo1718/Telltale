import numpy as np
import pandas as pd
import pytest

from telltale import detect, engine, residuals
from telltale.io import load_config
from telltale.schema import RunMeta
from telltale.sim.faults import inject_dropout
from telltale.sim.vehicle import simulate_stop

CFG = load_config("config/bike_sensors.yaml")
META = RunMeta(id="t", title="t", source="synthetic", seed=0)


def test_windows_merge_and_drop_blips():
    t = pd.Series(np.arange(0, 10, 0.1))
    z = pd.Series(np.zeros(len(t)))
    z[10:20] = 10  # 1.0 s window
    z[22:25] = 10  # merges (gap 0.2 s)
    z[60] = 10  # blip
    assert detect.windows(t, z, 6.0, 0.3, 0.5) == [pytest.approx((1.0, 2.4))]


def test_robust_z_flags_step():
    x = pd.Series(np.r_[np.random.default_rng(0).normal(0, 0.1, 500), np.full(50, 5.0)])
    assert residuals.robust_z(x).iloc[-1] > 6


def test_dropout_detected_with_overlap():
    df = simulate_stop(np.random.default_rng(1))
    df, fault = inject_dropout(df, "v_front", 5.0, 6.5)
    res = engine.analyze(df, META, CFG)
    assert len(res.incidents) == 1
    i = res.incidents[0]
    overlap = min(i.t_end, fault.t_end) - max(i.t_start, fault.t_start)
    assert overlap / (max(i.t_end, fault.t_end) - min(i.t_start, fault.t_start)) >= 0.5


def test_clean_run_has_no_incidents():
    for seed in range(20):
        df = simulate_stop(np.random.default_rng(seed))
        assert engine.analyze(df, META, CFG).incidents == []
