import numpy as np

from telltale.sim.faults import inject_dropout
from telltale.sim.vehicle import simulate_stop


def test_same_seed_identical():
    a = simulate_stop(np.random.default_rng(3))
    b = simulate_stop(np.random.default_rng(3))
    assert a.equals(b)


def test_stop_reaches_standstill_and_decel_matches():
    df = simulate_stop(np.random.default_rng(0), v0_mps=20, decel_mps2=4, noise_mps=0)
    assert df.v_front.iloc[-1] == 0
    t1, t2 = 4.0, 6.0  # inside the braking phase (starts at 3 s)
    v1 = df.loc[np.isclose(df.t, t1), "v_front"].iloc[0]
    v2 = df.loc[np.isclose(df.t, t2), "v_front"].iloc[0]
    assert np.isclose((v1 - v2) / (t2 - t1), 4.0)


def test_dropout_label_matches_zeroed_interval():
    df = simulate_stop(np.random.default_rng(0))
    out, fault = inject_dropout(df, "v_front", 5.0, 6.5)
    zeroed = out.loc[out.v_front == 0, "t"]
    assert fault.kind == "dropout" and fault.family == "sensor"
    assert zeroed.min() >= 5.0 and zeroed.max() < 6.5
    assert (out.loc[(out.t >= 5.0) & (out.t < 6.5), "v_front"] == 0).all()
    assert df.v_front.iloc[0] == out.v_front.iloc[0]  # original untouched
