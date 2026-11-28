"""Expected signal per channel and a split-conformal band around it.

The expected value of a channel is rebuilt from the OTHER channels, so a faulty sensor never
contaminates its own expectation. The band half-width is the (1-alpha) conformal quantile of
|measured - expected| on healthy samples of held-out calibration runs. Whole runs are the
exchangeable unit (split by seed); samples inside a run are autocorrelated, so the coverage on
test runs is reported as observed rather than assumed.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from telltale import residuals

# "brake" is a physical incident: the deceleration the brakes should give for the measured pressure.
KEYS = ["v_front", "v_rear", "v_gps", "a_imu", "p_brake", "T_disc", "brake"]
MEASURED = {"brake": "a_imu"}


def _slips(df: pd.DataFrame, cfg: dict, exclude: str | None = None) -> tuple[pd.Series, pd.Series]:
    """Expected wheel slip, from the speed of the OTHER speed sources (never `exclude`)."""
    a_s, _ = residuals.reference(df, cfg)
    others = [c for c in ("v_front", "v_rear", "v_gps") if c != exclude]
    v_ref = df[others].mean(axis=1)
    g2 = (np.maximum(-a_s, 0.0) / cfg["sim"]["gravity_mps2"]) ** 2
    return v_ref * cfg["sim"]["slip"]["front"] * g2, v_ref * cfg["sim"]["slip"]["rear"] * g2


def expected(df: pd.DataFrame, cfg: dict, key: str) -> pd.Series:
    """What `key` should read, from the other channels and the physics in the config."""
    sim, fs = cfg["sim"], cfg["sample_rate_hz"]
    vf, vr, vg = df["v_front"], df["v_rear"], df["v_gps"]
    sf, sr = _slips(df, cfg, exclude=key)
    if key == "v_front":
        return ((vr + (sr - sf)) + (vg - sf)) / 2
    if key == "v_rear":
        return ((vf - (sr - sf)) + (vg - sr)) / 2
    if key == "v_gps":
        return ((vf + sf) + (vr + sr)) / 2
    a_s, v_ref = residuals.reference(df, cfg)
    if key == "a_imu":
        h = max(1, int(round(cfg["residuals"]["smooth_s"] * fs / 2)))
        v_w = (vf + vr) / 2
        return (v_w.shift(-h) - v_w.shift(h)) / (2 * h / fs)
    force = residuals.braking_force_n(a_s, v_ref, sim)
    healthy_gain = sim["brake"]["gain_n_per_bar"] * cfg["regime"]["healthy_gain_ratio"]
    if key == "p_brake":
        return force / healthy_gain
    if key == "T_disc":
        return residuals.disc_temperature_model_c(df["t"], force, v_ref, sim)
    if key == "brake":
        # decel = -(gain*p)/m - coast. Defined only while braking: otherwise the drive force,
        # which this model does not know, sets the acceleration.
        a = -(healthy_gain * df["p_brake"]) / sim["mass_kg"] - residuals.coast_decel_mps2(
            v_ref, sim
        )
        braking = (df["p_brake"] > cfg["regime"]["p_min_bar"]) & (
            v_ref > cfg["regime"]["v_min_mps"]
        )
        return a.where(braking)
    raise KeyError(key)


def healthy_mask(df: pd.DataFrame, faults: list, margin_s: float) -> pd.Series:
    """Samples before the first injected fault (minus a margin), or the whole clean run.

    Samples after a fault are excluded on purpose: a hot disc and other physical effects outlive
    the labelled window, so only the pre-fault part is guaranteed healthy.
    """
    if not faults:
        return pd.Series(True, index=df.index)
    first = min(f.t_start for f in faults)
    return df["t"] < first - margin_s


def _residual(df: pd.DataFrame, cfg: dict, key: str) -> pd.Series:
    return (df[MEASURED.get(key, key)] - expected(df, cfg, key)).abs()


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal: the ceil((n+1)(1-alpha))-th smallest score."""
    n = len(scores)
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1])


def calibrate(runs: list[tuple[pd.DataFrame, list]], cfg: dict) -> dict:
    """Band half-widths per key from calibration runs (df, injected faults)."""
    u = cfg["uncertainty"]
    pooled: dict[str, list[np.ndarray]] = {k: [] for k in KEYS}
    for df, faults in runs:
        m = healthy_mask(df, faults, u["margin_s"])
        for k in KEYS:
            r = _residual(df, cfg, k)[m].dropna()
            pooled[k].append(r.to_numpy())
    q = {k: conformal_quantile(np.concatenate(v), u["alpha"]) for k, v in pooled.items()}
    return {
        "alpha": u["alpha"],
        "n_cal_runs": len(runs),
        "n_cal_samples": {k: int(sum(len(a) for a in v)) for k, v in pooled.items()},
        "q": {k: round(v, 4) for k, v in q.items()},
    }


def coverage(runs: list[tuple[pd.DataFrame, list]], conformal: dict, cfg: dict) -> dict:
    """Empirical coverage of the band on healthy samples of test runs, per key."""
    u = cfg["uncertainty"]
    per_run: dict[str, list[float]] = {k: [] for k in KEYS}
    for df, faults in runs:
        m = healthy_mask(df, faults, u["margin_s"])
        for k in KEYS:
            r = _residual(df, cfg, k)[m].dropna()
            if len(r):
                per_run[k].append(float((r <= conformal["q"][k]).mean()))
    return {
        "target": 1 - conformal["alpha"],
        "by_key": {
            k: {
                "coverage": float(np.mean(v)),
                "min_run_coverage": float(np.min(v)),
                "band_width": 2 * conformal["q"][k],
                "n_runs": len(v),
            }
            for k, v in per_run.items()
            if v
        },
    }


def band(df: pd.DataFrame, cfg: dict, key: str, conformal: dict, t0: float, t1: float) -> dict:
    """Expected signal with its band around an incident window, thinned for the JSON result."""
    u = cfg["uncertainty"]
    exp = expected(df, cfg, key)
    m = (df["t"] >= t0 - u["pad_s"]) & (df["t"] <= t1 + u["pad_s"]) & exp.notna()
    step = max(1, math.ceil(m.sum() / u["max_points"]))
    t, e = df["t"][m].iloc[::step], exp[m].iloc[::step]
    q = conformal["q"][key]
    return {
        "channel": MEASURED.get(key, key),
        "t": [round(float(x), 3) for x in t],
        "mean": [round(float(x), 3) for x in e],
        "lo": [round(float(x - q), 3) for x in e],
        "hi": [round(float(x + q), 3) for x in e],
        "half_width": round(q, 4),
        "coverage_target": 1 - conformal["alpha"],
    }
