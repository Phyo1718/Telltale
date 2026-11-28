import numpy as np
import pandas as pd

from telltale import detect, residuals
from telltale.io import load_config
from telltale.sim import faults as F
from telltale.sim.scenarios import urban_scenario
from telltale.sim.vehicle import simulate

CFG = load_config("config/bike_sensors.yaml")


def _clean_run(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return simulate(rng, CFG, urban_scenario(rng, CFG))


def _fired(df: pd.DataFrame, t0: float, t1: float) -> set[str]:
    ev = detect.detect_events(df["t"], residuals.compute(df, CFG), CFG)
    return {e.detector for e in ev if e.t_start <= t1 and e.t_end >= t0}


def test_clean_run_has_no_events_despite_hard_braking():
    """Slip guard: wheel slip under hard braking must not look like a sensor fault."""
    df = _clean_run()
    assert detect.detect_events(df["t"], residuals.compute(df, CFG), CFG) == []


def test_rear_wheel_fault_fails_rear_pairs_only():
    df, _ = F.inject_drift(_clean_run(), "v_rear", 20.0, 26.0, 0.4)
    fired = _fired(df, 20.0, 26.0)
    assert {"r_front_rear_mps", "r_rear_gps_mps"} <= fired
    assert "r_front_gps_mps" not in fired  # front and GPS still agree: the odd one out is v_rear


def test_imu_dropout_breaks_imu_cross_check():
    df, _ = F.inject_dropout(_clean_run(), "a_imu", 30.0, 35.0)
    assert {"r_imu_mps2", "var_a_imu"} & _fired(df, 30.0, 35.0)


def test_pressure_drift_reads_above_zero_at_rest():
    df, _ = F.inject_pressure_drift(_clean_run(), 20.0, 28.0, 0.2)
    assert "r_pressure_rest_bar" in _fired(df, 20.0, 28.0)


def test_stuck_sensor_has_zero_noise_level():
    df, _ = F.inject_stuck(_clean_run(), "v_front", 40.0, 46.0)
    r = residuals.compute(df, CFG)
    inside = (df["t"] > 41) & (df["t"] < 45)
    assert r.loc[inside, "var_v_front"].max() < r["var_v_front"].median() - 3


def test_spike_trips_jump_detector():
    df, f = F.inject_spike(_clean_run(), "p_brake", 20.0, 30.0, 4.0, 3, np.random.default_rng(0))
    assert "jump_p_brake" in _fired(df, f.t_start, f.t_end)


def test_disc_model_tracks_clean_temperature():
    """Model from decel + speed only should match the measured disc temperature when healthy."""
    df = _clean_run()
    r = residuals.compute(df, CFG)["r_disc_model_c"]
    assert r.abs().max() < 10.0


def test_robust_z_sigma_floor_and_nan():
    x = pd.Series([0.0, 0.0, 0.0, 0.001, np.nan, 5.0])
    z = residuals.robust_z(x, sigma_floor=0.5)
    assert np.isnan(z.iloc[4])
    assert z.iloc[-1] == 10.0
