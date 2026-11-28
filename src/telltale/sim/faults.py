"""Fault injectors. Every injector is labelled: it returns the ground-truth InjectedFault.

Sensor faults rewrite a channel after the simulation (inject_*). Physical faults change the
vehicle itself, so they are specs consumed by sim.vehicle.simulate (physical_*).
Intervals are half-open: [t_start, t_end).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from telltale.schema import InjectedFault


def _mask(df: pd.DataFrame, t_start: float, t_end: float) -> pd.Series:
    return (df.t >= t_start) & (df.t < t_end)


def inject_dropout(
    df: pd.DataFrame, channel: str, t_start: float, t_end: float
) -> tuple[pd.DataFrame, InjectedFault]:
    """Sensor reads 0 during the window."""
    out = df.copy()
    out.loc[_mask(out, t_start, t_end), channel] = 0.0
    return out, InjectedFault("dropout", "sensor", channel, t_start, t_end)


def inject_stuck(
    df: pd.DataFrame, channel: str, t_start: float, t_end: float
) -> tuple[pd.DataFrame, InjectedFault]:
    """Sensor freezes at its last value before the window."""
    out = df.copy()
    m = _mask(out, t_start, t_end)
    before = out.loc[out.t < t_start, channel]
    held = before.iloc[-1] if len(before) else out.loc[m, channel].iloc[0]
    out.loc[m, channel] = held
    return out, InjectedFault("stuck", "sensor", channel, t_start, t_end, {"value": float(held)})


def inject_spike(
    df: pd.DataFrame,
    channel: str,
    t_start: float,
    t_end: float,
    magnitude: float,
    count: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, InjectedFault]:
    """`count` single-sample outliers of ±magnitude inside the window."""
    out = df.copy()
    idx = np.flatnonzero(_mask(out, t_start, t_end).to_numpy())
    hit = rng.choice(idx, size=min(count, idx.size), replace=False)
    signs = rng.choice([-1.0, 1.0], size=hit.size)
    col = out.columns.get_loc(channel)
    out.iloc[hit, col] = out.iloc[hit, col].to_numpy() + signs * magnitude
    return out, InjectedFault(
        "spike", "sensor", channel, t_start, t_end, {"magnitude": magnitude, "count": int(hit.size)}
    )


def inject_drift(
    df: pd.DataFrame,
    channel: str,
    t_start: float,
    t_end: float,
    rate_per_s: float,
    hard_negative: bool = False,
) -> tuple[pd.DataFrame, InjectedFault]:
    """Additive offset growing linearly from 0 at t_start; gone after t_end."""
    out = df.copy()
    m = _mask(out, t_start, t_end)
    out.loc[m, channel] = out.loc[m, channel] + rate_per_s * (out.loc[m, "t"] - t_start)
    params: dict = {"rate_per_s": rate_per_s}
    if hard_negative:
        params["hard_negative"] = True
    return out, InjectedFault("drift", "sensor", channel, t_start, t_end, params)


def inject_noise_burst(
    df: pd.DataFrame,
    channel: str,
    t_start: float,
    t_end: float,
    sigma: float,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, InjectedFault]:
    """Extra Gaussian noise of std `sigma` inside the window."""
    out = df.copy()
    m = _mask(out, t_start, t_end)
    out.loc[m, channel] = out.loc[m, channel] + rng.normal(0, sigma, int(m.sum()))
    return out, InjectedFault("noise_burst", "sensor", channel, t_start, t_end, {"sigma": sigma})


def inject_pressure_drift(
    df: pd.DataFrame, t_start: float, t_end: float, rate_bar_per_s: float
) -> tuple[pd.DataFrame, InjectedFault]:
    """Hard negative: brake-pressure sensor reads high, so decel per measured bar falls like fade.

    Unlike fade, the disc temperature does not rise, and the sensor reads above zero at rest.
    """
    return inject_drift(df, "p_brake", t_start, t_end, rate_bar_per_s, hard_negative=True)


def physical_brake_fade(t_start: float, t_end: float, heat_mult: float) -> InjectedFault:
    """Extra disc heating: temperature rises and the brake gain falls with it."""
    return InjectedFault(
        "brake_fade", "physical", "brake", t_start, t_end, {"heat_mult": heat_mult}
    )


def physical_brake_degradation(t_start: float, t_end: float, severity: float) -> InjectedFault:
    """Brake gain falls by `severity` with no extra heat (worn pads, air in the line)."""
    return InjectedFault(
        "brake_degradation", "physical", "brake", t_start, t_end, {"severity": severity}
    )


def physical_load_change(t_start: float, t_end: float, delta: float) -> InjectedFault:
    """Mass rises by the fraction `delta` (passenger or cargo): decel per bar falls."""
    return InjectedFault("load_change", "physical", "mass", t_start, t_end, {"delta": delta})
