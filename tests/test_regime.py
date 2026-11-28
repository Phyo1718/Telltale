import numpy as np

from telltale import regime
from telltale.io import load_config
from telltale.sim import faults as F
from telltale.sim.scenarios import urban_scenario
from telltale.sim.vehicle import simulate

CFG = load_config("config/bike_sensors.yaml")


def _run(physical=(), seed: int = 3):
    rng = np.random.default_rng(seed)
    sc = urban_scenario(rng, CFG)
    return sc, simulate(rng, CFG, sc, physical=physical)


def test_cusum_single_drop_and_restart():
    z = np.array([0, 0, -6.0, 0, 0, 0])
    s, alarm = regime.cusum_down(z, k=0.5, h=4.0)
    assert alarm.tolist() == [False, False, True, False, False, False]
    assert s[3] == 0.0  # restarted after the alarm, no tail of repeated alarms


def test_cusum_accumulates_small_drops():
    _, alarm = regime.cusum_down(np.full(8, -1.5), k=0.5, h=4.0)
    assert alarm.any() and not alarm[:3].any()


def test_clean_run_has_no_regime_shift():
    _, df = _run()
    trace = regime.track(df, CFG)
    assert len(trace) >= 5
    assert not any(r["shift"] for r in trace)


def test_degradation_flags_the_braking_inside_its_window():
    sc, _ = _run()
    t0, dur, _p = sc.brake_events[3]
    f = F.physical_brake_degradation(t0 - 1.0, t0 + dur + 1.0, 0.6)
    _, df = _run(physical=[f])
    spans = regime.shift_windows(regime.track(df, CFG))
    assert any(a <= t0 + dur and b >= t0 for a, b in spans)
    # widened across the unobserved gaps, but never beyond the neighbouring brake events
    assert all(b - a < 15.0 for a, b in spans)


def test_underreading_pressure_sensor_inflates_gain_ratio():
    """Gain above spec is impossible physically, so it can only be a pressure-sensor fault."""
    _, df = _run()
    df.loc[:, "p_brake"] = df["p_brake"] * 0.3
    trace = regime.track(df, CFG)
    assert all(r["gain_ratio"] > 1.5 for r in trace)  # less pressure for the same decel


def test_load_change_shows_as_slow_reacceleration():
    sc, base = _run()
    t0, dur, _p = sc.brake_events[3]
    f = F.physical_load_change(t0 - 1.0, t0 + dur + 6.0, 0.5)
    _, df = _run(physical=[f])
    healthy = [
        r["mass_ratio"] for r in regime.track(base, CFG) if r["mass_ratio"] == r["mass_ratio"]
    ]
    loaded = [
        r for r in regime.track(df, CFG) if r["t_start"] >= t0 - 1.0 and r["t_end"] <= t0 + dur + 1
    ]
    assert max(healthy) < 1.1
    assert loaded and loaded[0]["mass_ratio"] > 1.3
