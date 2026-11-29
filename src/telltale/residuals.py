"""Cross-check residuals between redundant sensors and physics.

Every residual is a named pandas Series in its own unit (name ends in the unit). All constants
come from the sensor config (`residuals`, `sim`), none are hard-coded here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CHANNELS = ["v_front", "v_rear", "v_gps", "a_imu", "p_brake", "T_disc"]


def channels(cfg: dict) -> list[str]:
    """Channels this sensor config provides (a car has no brake pressure or disc temperature)."""
    return cfg.get("channels", CHANNELS)


def front_minus_rear(df: pd.DataFrame) -> pd.Series:
    return df["v_front"] - df["v_rear"]


def robust_z(x: pd.Series, sigma_floor: float = 1e-6) -> pd.Series:
    """Global median/MAD z-score (1.4826 makes MAD comparable to sigma).

    Global, not rolling: a dropout is a large sustained step and a rolling baseline would absorb it.
    `sigma_floor` stops a near-perfect clean residual from turning tiny wobbles into huge z.
    NaN samples (residual not defined there) stay NaN.
    """
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    return (x - med) / max(1.4826 * mad, sigma_floor)


def _odd(n: float) -> int:
    n = max(int(round(n)), 1)
    return n if n % 2 else n + 1


def _roll_mean(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, center=True, min_periods=1).mean()


def coast_decel_mps2(v: pd.Series, sim: dict) -> pd.Series:
    """Deceleration from drag + rolling resistance alone (no brake)."""
    m, g = sim["mass_kg"], sim["gravity_mps2"]
    return (sim["drag_kg_per_m"] * v**2 + sim["c_rr"] * m * g) / m


def braking_force_n(a_smooth: pd.Series, v: pd.Series, sim: dict) -> pd.Series:
    """Brake force implied by the measured deceleration. Independent of the brake gain."""
    m, g = sim["mass_kg"], sim["gravity_mps2"]
    f = m * (-a_smooth) - sim["drag_kg_per_m"] * v**2 - sim["c_rr"] * m * g
    return f.clip(lower=0.0).where(v > 0, 0.0)


def disc_temperature_model_c(
    t: pd.Series, f_brake_n: pd.Series, v: pd.Series, sim: dict
) -> pd.Series:
    """Disc temperature predicted from heat in (brake force x speed) and cooling out.

    Uses only the decel-implied force, so it does not depend on the brake gain or the pressure
    sensor. Real brake fade (extra heating) therefore shows up as measured T above this model.
    """
    b = sim["brake"]
    dt = np.diff(t.to_numpy(), prepend=t.iloc[0])
    f, vv = f_brake_n.to_numpy(), v.to_numpy()
    out = np.empty(len(t))
    temp = b["t_ambient_c"]
    for i in range(len(t)):
        heat = b["heat_fraction"] * f[i] * vv[i]
        cool = (b["cool_h0_w_per_k"] + b["cool_h1_w_per_k_per_mps"] * vv[i]) * (
            temp - b["t_ambient_c"]
        )
        temp += dt[i] * (heat - cool) / b["disc_heat_capacity_j_per_k"]
        out[i] = temp
    return pd.Series(out, index=t.index)


def reference(df: pd.DataFrame, cfg: dict) -> tuple[pd.Series, pd.Series]:
    """Smoothed IMU decel and a speed reference robust to one bad speed sensor."""
    n = _odd(cfg["residuals"]["smooth_s"] * cfg["sample_rate_hz"])
    v_ref = pd.concat([df["v_front"], df["v_rear"], df["v_gps"]], axis=1).median(axis=1)
    return _roll_mean(df["a_imu"], n), v_ref


def compute(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """All residual series for one run, indexed like `df`."""
    rc, sim = cfg["residuals"], cfg["sim"]
    have = channels(cfg)
    fs = cfg["sample_rate_hz"]
    n = _odd(rc["smooth_s"] * fs)
    h = n // 2
    vf, vr, vg = df["v_front"], df["v_rear"], df["v_gps"]

    a_s = _roll_mean(df["a_imu"], n)
    v_ref = pd.concat([vf, vr, vg], axis=1).median(axis=1)  # robust to one bad speed sensor
    decel_g2 = (np.maximum(-a_s, 0.0) / sim["gravity_mps2"]) ** 2
    # Slip guard: hard braking makes the wheels read low by coeff*(decel/g)^2 (physics, in config).
    slip_f = v_ref * sim["slip"]["front"] * decel_g2
    slip_r = v_ref * sim["slip"]["rear"] * decel_g2

    out: dict[str, pd.Series] = {}
    out["r_front_rear_mps"] = _roll_mean(vf - vr, n) - (slip_r - slip_f)
    out["r_front_gps_mps"] = _roll_mean(vf - vg, n) + slip_f
    out["r_rear_gps_mps"] = _roll_mean(vr - vg, n) + slip_r

    v_w = (vf + vr) / 2
    out["r_imu_mps2"] = a_s - (v_w.shift(-h) - v_w.shift(h)) / (2 * h / fs)

    if "p_brake" in have:
        # Brake pressure must read ~0 whenever the bike is not decelerating beyond coasting.
        excess = (
            (-a_s - coast_decel_mps2(v_ref, sim))
            .rolling(_odd(rc["rest_window_s"] * fs), center=True, min_periods=1)
            .max()
        )
        # A stopped bike can hold pressure at zero decel, so the check only applies while rolling.
        rolling = v_ref > rc["v_moving_mps"]
        out["r_pressure_rest_bar"] = df["p_brake"].where(
            (excess < rc["rest_excess_mps2"]) & rolling
        )
    if "T_disc" in have:
        f_brake = braking_force_n(a_s, v_ref, sim)
        out["r_disc_model_c"] = df["T_disc"] - disc_temperature_model_c(
            df["t"], f_brake, v_ref, sim
        )

    # Per-channel noise level (|2nd difference| ignores slow signal changes) and spikes.
    nv = _odd(rc["var_window_s"] * fs)
    nj = _odd(rc["jump_window_s"] * fs)
    for ch in have:
        d2 = df[ch].diff().diff().abs()
        # A quantile, not a std: brake edges hit a few samples of the window, noise hits all.
        if ch not in rc["var_skip"]:
            lvl = d2.rolling(nv, center=True, min_periods=nv // 2).quantile(rc["var_quantile"])
            out[f"var_{ch}"] = np.log(lvl + rc["var_eps"])
        jump = df[ch] - df[ch].rolling(nj, center=True, min_periods=1).median()
        if ch == "a_imu":  # decel falls to 0 in one step when the bike stops
            moving = v_ref.rolling(nj, center=True, min_periods=1).min() > rc["v_moving_mps"]
            jump = jump.where(moving)
        out[f"jump_{ch}"] = jump
    return pd.DataFrame(out)
