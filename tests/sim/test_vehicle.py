import numpy as np

from telltale.sim.scenarios import urban_scenario
from telltale.sim.vehicle import CHANNELS, simulate


def _run(cfg, seed=9):
    ss_scn, _, ss_sim, _ = np.random.SeedSequence(seed).spawn(4)
    sc = urban_scenario(np.random.default_rng(ss_scn), cfg)
    return simulate(np.random.default_rng(ss_sim), cfg, sc), sc


def test_columns_and_length(cfg):
    df, sc = _run(cfg)
    assert list(df.columns) == ["t", *CHANNELS]
    assert len(df) == int(sc.duration_s * 50)


def test_cruise_reaches_target_and_brakes_to_lower_speed(cfg):
    df, sc = _run(cfg)
    assert abs(df.v_gps[(df.t > 1) & (df.t < 5)].mean() - sc.v_target_mps) < 0.6
    t0, dur, _ = sc.brake_events[0]
    during = df[(df.t > t0 + dur - 0.3) & (df.t < t0 + dur)].v_front.mean()
    assert during < sc.v_target_mps - 3
    assert df.v_front.min() > -0.5  # no meaningful reverse motion (noise only)


def test_disc_heats_while_braking_and_cools_after(cfg):
    df, sc = _run(cfg)
    t0, dur, _ = sc.brake_events[0]
    t_end = t0 + dur
    before = df[(df.t > t0 - 1) & (df.t < t0)].T_disc.mean()
    peak = df[(df.t > t_end - 0.5) & (df.t < t_end + 0.5)].T_disc.mean()
    later = df[(df.t > t_end + 4) & (df.t < t_end + 5)].T_disc.mean()
    assert peak > before + 5
    assert later < peak


def test_front_wheel_slips_less_than_rear_under_hard_braking(cfg):
    df, sc = _run(cfg)
    braking = df[df.p_brake > 4]
    cruise = df[(df.t > 2) & (df.t < 5)]
    assert (braking.v_front - braking.v_rear).mean() > (
        cruise.v_front - cruise.v_rear
    ).mean() + 0.02


def test_gps_is_sample_and_hold(cfg):
    df, _ = _run(cfg)
    changes = (df.v_gps.diff().fillna(0) != 0).sum()
    assert changes <= len(df) / 5 + 1  # 10 Hz on a 50 Hz grid
