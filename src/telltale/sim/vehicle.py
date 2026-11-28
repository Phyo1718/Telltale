"""1-D longitudinal bike model with redundant, noisy sensors.

simulate_stop() is the M1 constant-decel stop (M1 walking skeleton, kept for its physics tests).
simulate() is the M2 model: drag, rolling resistance, hydraulic brake with disc temperature
and fade, wheel slip, per-channel noise. Physical faults act inside the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from telltale.schema import InjectedFault

CHANNELS = ["v_front", "v_rear", "v_gps", "a_imu", "p_brake", "T_disc"]


def simulate_stop(
    rng: np.random.Generator,
    v0_mps: float = 20.0,
    decel_mps2: float = 4.0,
    cruise_s: float = 3.0,
    rate_hz: int = 50,
    noise_mps: float = 0.05,
) -> pd.DataFrame:
    """Cruise at v0, brake at constant decel to standstill, then rest.

    Columns: t, v_front, v_rear.
    """
    brake_s = v0_mps / decel_mps2
    t = np.arange(0, cruise_s + brake_s + 2.0, 1 / rate_hz)
    v = np.where(t < cruise_s, v0_mps, np.maximum(v0_mps - decel_mps2 * (t - cruise_s), 0.0))
    return pd.DataFrame(
        {
            "t": t,
            "v_front": v + rng.normal(0, noise_mps, t.size),
            "v_rear": v + rng.normal(0, noise_mps, t.size),
        }
    )


@dataclass
class Scenario:
    """Commanded brake events: (t_start_s, duration_s, pressure_bar)."""

    duration_s: float
    v_target_mps: float
    brake_events: list[tuple[float, float, float]] = field(default_factory=list)


def _window_array(t: np.ndarray, faults: list[InjectedFault], kind: str, fn) -> np.ndarray:
    """Per-sample multiplier built from the physical faults of one kind (1.0 elsewhere)."""
    out = np.ones_like(t)
    for f in faults:
        if f.kind != kind:
            continue
        m = (t >= f.t_start) & (t < f.t_end)
        out[m] = fn(f, t[m])
    return out


def simulate(
    rng: np.random.Generator,
    cfg: dict,
    scenario: Scenario,
    physical: list[InjectedFault] | tuple = (),
    rate_hz: int = 50,
) -> pd.DataFrame:
    """Run the model. Returns columns t + CHANNELS. Ground truth is not in the output."""
    c = cfg["sim"]
    b = c["brake"]
    g = c["gravity_mps2"]
    dt = 1.0 / rate_hz
    t = np.arange(0.0, scenario.duration_s, dt)
    n = t.size

    p_cmd = np.zeros(n)
    for t0, dur, p in scenario.brake_events:
        p_cmd[(t >= t0) & (t < t0 + dur)] = p

    physical = [f for f in physical if f.family == "physical"]
    heat_mult = _window_array(
        t, physical, "brake_fade", lambda f, tt: np.full(tt.size, f.params["heat_mult"])
    )
    gain_scale = _window_array(
        t,
        physical,
        "brake_degradation",
        # ramp to full severity over the first half of the window, hold, then release at t_end
        lambda f, tt: (
            1.0
            - f.params["severity"]
            * np.clip((tt - f.t_start) / max((f.t_end - f.t_start) / 2, 1e-9), 0, 1)
        ),
    )
    mass_scale = _window_array(
        t, physical, "load_change", lambda f, tt: np.full(tt.size, 1.0 + f.params["delta"])
    )

    v = np.empty(n)
    a = np.empty(n)
    T = np.empty(n)
    p_hyd = np.empty(n)
    v_i, T_i, p_i = scenario.v_target_mps, b["t_ambient_c"], 0.0
    for i in range(n):
        m = c["mass_kg"] * mass_scale[i]
        p_i += (p_cmd[i] - p_i) * dt / b["pressure_tau_s"]
        fade = max(b["fade_floor"], 1.0 - b["fade_per_k"] * max(0.0, T_i - b["fade_onset_c"]))
        f_brake = b["gain_n_per_bar"] * gain_scale[i] * fade * p_i if v_i > 0 else 0.0
        f_drag = (c["drag_kg_per_m"] * v_i**2 + c["c_rr"] * m * g) if v_i > 0 else 0.0
        braking = p_cmd[i] > 0.05
        f_drive = (
            0.0
            if braking
            else float(
                np.clip(
                    c["speed_kp_n_per_mps"] * (scenario.v_target_mps - v_i),
                    0,
                    c["drive_force_max_n"],
                )
            )
        )
        v_new = max(v_i + (f_drive - f_brake - f_drag) / m * dt, 0.0)
        a[i] = (v_new - v_i) / dt
        v_i = v_new
        heat_w = b["heat_fraction"] * f_brake * v_i * heat_mult[i]
        cool_w = (b["cool_h0_w_per_k"] + b["cool_h1_w_per_k_per_mps"] * v_i) * (
            T_i - b["t_ambient_c"]
        )
        T_i += dt * (heat_w - cool_w) / b["disc_heat_capacity_j_per_k"]
        v[i], T[i], p_hyd[i] = v_i, T_i, p_i

    nz = c["noise"]
    decel_g = np.maximum(-a, 0.0) / g
    gps_hold = max(1, round(rate_hz / c["gps_rate_hz"]))
    gps_idx = (np.arange(n) // gps_hold) * gps_hold
    v_gps = v + rng.normal(0, nz["v_gps_mps"], n)
    return pd.DataFrame(
        {
            "t": t,
            "v_front": v * (1 - c["slip"]["front"] * decel_g**2)
            + rng.normal(0, nz["v_wheel_mps"], n),
            "v_rear": v * (1 - c["slip"]["rear"] * decel_g**2)
            + rng.normal(0, nz["v_wheel_mps"], n),
            "v_gps": v_gps[gps_idx],
            "a_imu": a + c["imu_bias_mps2"] + rng.normal(0, nz["a_imu_mps2"], n),
            "p_brake": np.maximum(p_hyd + rng.normal(0, nz["p_brake_bar"], n), 0.0),
            "T_disc": T + rng.normal(0, nz["t_disc_c"], n),
        }
    )
