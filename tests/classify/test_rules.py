import numpy as np
import pandas as pd

from telltale import engine
from telltale.classify import rules
from telltale.detect import Event
from telltale.io import load_config
from telltale.schema import RunMeta
from telltale.sim import faults as F
from telltale.sim.scenarios import build_run, named_run

CFG = load_config("config/bike_sensors.yaml")
META = RunMeta(id="t", title="t", source="synthetic", seed=0)


def _ev(*names):
    return {n: Event(n, 0.0, 1.0, 10.0) for n in names}


def test_odd_one_out_among_speed_sources():
    assert rules.sensor_channel(_ev("r_front_rear_mps", "r_front_gps_mps")) == "v_front"
    assert rules.sensor_channel(_ev("r_front_rear_mps", "r_rear_gps_mps")) == "v_rear"
    assert rules.sensor_channel(_ev("r_front_gps_mps", "r_rear_gps_mps")) == "v_gps"


def test_imu_check_outranks_pressure_at_rest():
    """A dead IMU makes the bike look 'not braking', which fakes a pressure-at-rest alarm."""
    assert rules.sensor_channel(_ev("r_imu_mps2", "r_pressure_rest_bar")) == "a_imu"
    assert rules.sensor_channel(_ev("r_pressure_rest_bar")) == "p_brake"


def test_longest_run():
    assert rules._longest_run(pd.Series([0, 1, 1, 1, 0, 1, 1], dtype=bool)) == 3
    assert rules._longest_run(pd.Series([0, 0], dtype=bool)) == 0


def _kinds(df):
    return [(i.family, i.kind, i.channel) for i in engine.analyze(df, META, CFG).incidents]


def test_each_sensor_signature_gets_its_kind():
    base, _, _ = build_run(5, CFG, plan=[])
    rng = np.random.default_rng(0)
    cases = {
        "dropout": F.inject_dropout(base, "v_rear", 40.0, 45.0)[0],
        "stuck": F.inject_stuck(base, "p_brake", 30.0, 36.0)[0],
        "spike": F.inject_spike(base, "a_imu", 40.0, 48.0, 4.0, 5, rng)[0],
        "noise_burst": F.inject_noise_burst(base, "v_front", 40.0, 46.0, 1.0, rng)[0],
        "drift": F.inject_drift(base, "v_gps", 40.0, 48.0, 0.4)[0],
    }
    for kind, df in cases.items():
        got = _kinds(df)
        assert len(got) == 1 and got[0][0] == "sensor", (kind, got)
        assert got[0][1] == kind, (kind, got)


def test_run09_is_physical_fade_not_a_sensor_fault():
    """The headline story: the brakes fade (physics), no sensor is lying."""
    df, meta, faults = named_run("run09", CFG)
    inc = engine.analyze(df, meta, CFG).incidents
    assert [(i.family, i.kind) for i in inc] == [("physical", "brake_fade")]
    assert inc[0].t_start < faults[0].t_end and inc[0].t_end > faults[0].t_start


def test_pressure_drift_is_not_mistaken_for_fade():
    base, _, _ = build_run(5, CFG, plan=[])
    df, _ = F.inject_pressure_drift(base, 20.0, 30.0, 0.2)
    got = _kinds(df)
    assert ("sensor", "drift", "p_brake") in got
    assert all(k[1] != "brake_fade" for k in got)
