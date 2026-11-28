import numpy as np
import pytest

from telltale.sim import faults as F
from telltale.sim.scenarios import urban_scenario
from telltale.sim.vehicle import simulate

T0, T1 = 30.0, 36.0


@pytest.fixture()
def base(cfg):
    ss_scn, _, ss_sim, _ = np.random.SeedSequence(9).spawn(4)
    sc = urban_scenario(np.random.default_rng(ss_scn), cfg)
    return simulate(np.random.default_rng(ss_sim), cfg, sc), sc, ss_sim


def _changed_times(a, b, channel):
    return a.t[(a[channel] != b[channel]).to_numpy()]


def _check_interval(base_df, out, label, channel):
    changed = _changed_times(base_df, out, channel)
    assert len(changed) > 0
    assert changed.min() >= label.t_start and changed.max() < label.t_end
    other = [c for c in out.columns if c not in (channel,)]
    assert out[other].equals(base_df[other])  # only the target channel is touched
    assert label.family == "sensor" and label.channel == channel
    assert (label.t_start, label.t_end) == (T0, T1)


def test_dropout(base):
    df = base[0]
    out, lab = F.inject_dropout(df, "v_front", T0, T1)
    _check_interval(df, out, lab, "v_front")
    assert (out.loc[(out.t >= T0) & (out.t < T1), "v_front"] == 0).all()


def test_stuck(base):
    df = base[0]
    out, lab = F.inject_stuck(df, "v_gps", T0, T1)
    _check_interval(df, out, lab, "v_gps")
    held = out.loc[(out.t >= T0) & (out.t < T1), "v_gps"]
    assert held.nunique() == 1 and held.iloc[0] == lab.params["value"]


def test_spike(base):
    df = base[0]
    out, lab = F.inject_spike(df, "a_imu", T0, T1, 4.0, 5, np.random.default_rng(0))
    _check_interval(df, out, lab, "a_imu")
    assert len(_changed_times(df, out, "a_imu")) == 5
    assert np.allclose((out.a_imu - df.a_imu).abs()[out.a_imu != df.a_imu], 4.0)


def test_drift(base):
    df = base[0]
    out, lab = F.inject_drift(df, "v_rear", T0, T1, 0.5)
    _check_interval(df, out, lab, "v_rear")
    d = (out.v_rear - df.v_rear)[(df.t >= T0) & (df.t < T1)]
    assert d.iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert d.iloc[-1] == pytest.approx(0.5 * (T1 - T0), abs=0.05)


def test_noise_burst(base):
    df = base[0]
    out, lab = F.inject_noise_burst(df, "T_disc", T0, T1, 3.0, np.random.default_rng(0))
    _check_interval(df, out, lab, "T_disc")
    d = (out.T_disc - df.T_disc)[(df.t >= T0) & (df.t < T1)]
    assert d.std() == pytest.approx(3.0, rel=0.2)


def test_pressure_drift_is_labelled_hard_negative_and_leaves_temperature_alone(base):
    df = base[0]
    out, lab = F.inject_pressure_drift(df, T0, T1, 0.4)
    _check_interval(df, out, lab, "p_brake")
    assert lab.params["hard_negative"] is True and lab.kind == "drift"
    assert out.T_disc.equals(df.T_disc)


# ---- physical faults: they act inside the model, so compare against a fault-free run ----


def _with(base, cfg, fault):
    df, sc, ss_sim = base
    return simulate(np.random.default_rng(ss_sim), cfg, sc, [fault])


def _gain(df, t0, t1):
    s = df[(df.t >= t0) & (df.t < t1) & (df.p_brake > 3)]
    return -s.a_imu.mean() / s.p_brake.mean()


# Brake events of seed 9 sit near 20, 32, 41, 52, 65 s: a long window catches several.
P0, P1 = 28.0, 60.0


def test_physical_effects_start_at_the_labelled_time(base, cfg):
    for fault in (
        F.physical_brake_fade(P0, P1, 20.0),
        F.physical_brake_degradation(P0, P1, 0.5),
        F.physical_load_change(P0, P1, 0.5),
    ):
        out = _with(base, cfg, fault)
        before = out.t < fault.t_start
        assert out[before].equals(base[0][before]), fault.kind
        assert fault.family == "physical"


def test_brake_fade_heats_disc_and_cuts_gain(base, cfg):
    df = base[0]
    out = _with(base, cfg, F.physical_brake_fade(P0, P1, 20.0))
    assert out.T_disc.max() > df.T_disc.max() + 60
    assert _gain(out, 50, P1) < 0.7 * _gain(df, 50, P1)


def test_degradation_cuts_gain_without_heat(base, cfg):
    df = base[0]
    out = _with(base, cfg, F.physical_brake_degradation(P0, P1, 0.5))
    assert _gain(out, 50, P1) < 0.8 * _gain(df, 50, P1)
    assert out[(out.t >= P0) & (out.t < P1)].T_disc.max() < df.T_disc.max() + 15


def test_load_change_lowers_decel_per_bar(base, cfg):
    df = base[0]
    out = _with(base, cfg, F.physical_load_change(P0, P1, 0.5))
    assert _gain(out, 50, P1) < 0.85 * _gain(df, 50, P1)
