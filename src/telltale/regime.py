"""Regime tracker: brake gain per brake event, then CUSUM on its log.

A physical shift (fade, worn pads, heavier load) lowers the deceleration you get per bar of
pressure while the redundant sensors still agree with each other. Sensor faults are told apart
from it later, in the classifier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from telltale import residuals


def brake_gain_events(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per brake event: force implied by decel divided by measured pressure, vs spec."""
    rg, sim, fs = cfg["regime"], cfg["sim"], cfg["sample_rate_hz"]
    a_s, v_ref = residuals.reference(df, cfg)
    force = residuals.braking_force_n(a_s, v_ref, sim)
    p = df["p_brake"].rolling(int(rg["p_smooth_s"] * fs), center=True, min_periods=1).mean()
    active = ((p > rg["p_min_bar"]) & (v_ref > rg["v_min_mps"])).to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    rows = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        a += int(rg["trim_s"] * fs)  # pressure lag: skip the build-up
        if (b - a) / fs < rg["min_event_s"]:
            continue
        gain = float(force.iloc[a:b].sum() / p.iloc[a:b].sum())
        # Re-acceleration right after the stop: with more mass the same drive force accelerates
        # less, which is how a heavier load is told apart from weaker brakes.
        after = (df["t"] > df["t"].iloc[b - 1] + rg["reaccel_from_s"]) & (
            df["t"] <= df["t"].iloc[b - 1] + rg["reaccel_to_s"]
        )
        peak = float(a_s[after].max()) if after.any() else float("nan")
        nominal = sim["drive_force_max_n"] / sim["mass_kg"] - sim["c_rr"] * sim["gravity_mps2"]
        mass_ratio = nominal / peak if peak > 0 else float("nan")
        rows.append(
            {
                "t_start": float(df["t"].iloc[a]),
                "t_end": float(df["t"].iloc[b - 1]),
                "gain_ratio": gain / sim["brake"]["gain_n_per_bar"],
                "p_mean_bar": float(p.iloc[a:b].mean()),
                "T_disc_c": float(df["T_disc"].iloc[a:b].mean()),
                "mass_ratio": mass_ratio,
            }
        )
    return pd.DataFrame(
        rows, columns=["t_start", "t_end", "gain_ratio", "p_mean_bar", "T_disc_c", "mass_ratio"]
    )


def cusum_down(z: np.ndarray, k: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """One-sided CUSUM for downward shifts. Returns (statistic, alarm mask).

    s_t = max(0, s_{t-1} - z_t - k): a run of small drops pushes it past h. It restarts at 0 after
    an alarm, otherwise the alarm would keep firing for events after the shift has ended.
    """
    s = np.zeros(len(z))
    alarm = np.zeros(len(z), dtype=bool)
    acc = 0.0
    for i, zi in enumerate(z):
        acc = max(0.0, acc - zi - k)
        s[i] = acc
        if acc > h:
            alarm[i] = True
            acc = 0.0
    return s, alarm


def track(df: pd.DataFrame, cfg: dict) -> list[dict]:
    """Regime trace: one dict per brake event with its gain, z-score, CUSUM and alarm flag.

    The baseline is a fixed healthy gain ratio (the estimator reads ~0.92 of spec because of
    pressure lag and slip; calibrated on train clean runs, stored in config). A per-run median
    would be pulled down in runs where several events are already degraded, and hide the shift.
    """
    rg = cfg["regime"]
    ev = brake_gain_events(df, cfg)
    if ev.empty:
        return []
    lg = np.log(np.maximum(ev["gain_ratio"].to_numpy(), 1e-3))
    z = (lg - np.log(rg["healthy_gain_ratio"])) / rg["sigma_log"]
    s, alarm = cusum_down(z, rg["cusum_k"], rg["cusum_h"])
    alarm |= z < -rg["z_event"]  # one clearly low event is enough; CUSUM catches the gradual ones
    out = ev.round(3).to_dict("records")
    for row, zi, si, ai in zip(out, z, s, alarm, strict=True):
        row.update(z=round(float(zi), 2), cusum=round(float(si), 2), shift=bool(ai))
    return out


def shift_windows(
    trace: list[dict], max_extend_s: float = float("inf")
) -> list[tuple[float, float]]:
    """Time spans of consecutive flagged brake events, widened across the unobserved gaps.

    The gain is only measurable while braking, so a shift began somewhere between the last
    healthy event and the first flagged one (and ended between the last flagged one and the next
    healthy one). Without other information the midpoint of each gap is the best estimate, capped
    at `max_extend_s` per side so a long quiet gap does not stretch the window.
    """
    spans: list[tuple[float, float]] = []
    i, n = 0, len(trace)
    while i < n:
        if not trace[i]["shift"]:
            i += 1
            continue
        j = i
        while j + 1 < n and trace[j + 1]["shift"]:
            j += 1
        a, b = trace[i]["t_start"], trace[j]["t_end"]
        if i > 0:
            mid = (trace[i - 1]["t_end"] + trace[i]["t_start"]) / 2
            a = max(mid, a - max_extend_s)
        if j + 1 < n:
            mid = (trace[j]["t_end"] + trace[j + 1]["t_start"]) / 2
            b = min(mid, b + max_extend_s)
        spans.append((a, b))
        i = j + 1
    return spans
