from pathlib import Path

import numpy as np
import pytest
from scripts.extract_comma_sample import FS_HZ, GNSS_LAG_S, P, build_run
from scripts.generate_dataset import CAR_CONFIG, make_real_run

from telltale import engine, io, residuals

ROOT = Path(__file__).resolve().parents[1]


def test_car_config_has_no_brake_residuals():
    cfg = io.load_config(CAR_CONFIG)
    df, _, _ = make_real_run()
    r = residuals.compute(df, cfg)
    assert not [c for c in r.columns if "pressure" in c or "disc" in c or "p_brake" in c]
    res = engine.analyze(df, io.load_run(ROOT / "data/samples/run_comma.parquet")[1], cfg)
    assert res.regime_trace == []


def test_real_run_finds_each_injected_sensor_fault():
    df, meta, faults = make_real_run()
    res = engine.analyze(df, meta, io.load_config(CAR_CONFIG))
    assert meta.source == "real"
    got = [(i.family, i.kind, i.channel) for i in res.incidents]
    assert got == [("sensor", f.kind, f.channel) for f in faults]
    for i, f in zip(res.incidents, faults, strict=True):
        assert i.t_start < f.t_end and i.t_end > f.t_start
        assert i.confidence is None and not i.shap  # rules only


def test_clean_real_segment_raises_nothing():
    df, meta = io.load_run(ROOT / "data/samples/comma_clean.parquet")
    assert meta.source == "real"
    assert engine.analyze(df, meta, io.load_config(CAR_CONFIG)).incidents == []


def test_model_refused_for_car_channels():
    df, meta, _ = make_real_run()
    with pytest.raises(ValueError, match="bike channel set"):
        engine.analyze(df, meta, io.load_config(CAR_CONFIG), object())


def test_extract_channels_rate_axis_and_gnss_lag():
    # 30 s: accelerate, cruise, brake. IMU axis 1 is longitudinal (axes 0, 2 carry gravity/noise).
    rng = np.random.default_rng(0)
    t_end = 30.0

    def speed(t):
        return np.interp(t, [0, 8, 18, 28, 30], [0, 12, 12, 0, 0])

    wt = np.arange(0, t_end, 1 / 88)
    wv = np.tile(speed(wt)[:, None], (1, 4)) + rng.normal(0, 0.02, (len(wt), 4))
    it = np.arange(0, t_end, 1 / 110)
    acc = np.gradient(speed(it), it)
    iv = np.c_[rng.normal(0, 0.05, len(it)), acc + 0.8, np.full(len(it), -9.8)]
    gt = np.arange(0.1, t_end, 0.2)
    gv = np.zeros((len(gt), 6))
    gv[:, 2] = speed(gt - GNSS_LAG_S)  # a lagging fix, as the u-blox delivers it
    log = {
        f"{P}CAN__wheel_speed__t": wt,
        f"{P}CAN__wheel_speed__value": wv,
        f"{P}IMU__accelerometer__t": it,
        f"{P}IMU__accelerometer__value": iv,
        f"{P}GNSS__live_gnss_ublox__t": gt,
        f"{P}GNSS__live_gnss_ublox__value": gv,
    }
    df, info = build_run(log)
    assert list(df.columns) == ["t", "v_front", "v_rear", "v_gps", "a_imu"]
    assert np.allclose(np.diff(df.t), 1 / FS_HZ)
    assert info["axis"] == 1 and info["sign"] == 1.0
    cruise = slice(
        10 * FS_HZ, 17 * FS_HZ
    )  # true acceleration is 0 here; the +0.8 offset is removed
    assert abs(df.a_imu[cruise].mean()) < 0.15
    # after lag compensation GPS follows the wheels to within the 5 Hz hold
    mid = slice(2 * FS_HZ, 26 * FS_HZ)
    assert np.abs(df.v_gps[mid] - df.v_front[mid]).mean() < 0.35
