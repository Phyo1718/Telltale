"""Fixed-length feature vector for one candidate incident (input of the GBT)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from telltale.classify.rules import longest_run, shift_rows
from telltale.detect import Group, detector_params

# Neutral values when the regime tracker saw no shift: healthy gain, ambient disc, nominal mass.
HEALTHY_GAIN, AMBIENT_C, NOMINAL_MASS = 0.92, 20.0, 1.0


def feature_names(resid_columns: list[str]) -> list[str]:
    return [f"z_{c}" for c in resid_columns] + [
        "duration_s",
        "n_detectors",
        "gain_ratio_min",
        "T_disc_c_max",
        "mass_ratio_max",
        "n_shift_events",
        "zero_run_s",
        "frozen_run_s",
        "n_jump_flagged",
    ]


def extract(
    g: Group,
    df: pd.DataFrame,
    zf: pd.DataFrame,
    trace: list[dict],
    cfg: dict,
    channel: str | None,
) -> dict[str, float]:
    """`zf` holds the robust z of every residual. `channel` is the rule-attributed sensor channel,
    or None when only the regime tracker fired."""
    fs = cfg["sample_rate_hz"]
    m = (df["t"] >= g.t_start) & (df["t"] <= g.t_end)
    out: dict[str, float] = {}
    for c in zf.columns:  # signed z at the largest |z| inside the window (0 where undefined)
        zz = zf.loc[m, c].dropna()
        out[f"z_{c}"] = float(zz.iloc[zz.abs().argmax()]) if len(zz) else 0.0
    rows = shift_rows(g, trace)
    ratios = [r["mass_ratio"] for r in rows if r["mass_ratio"] == r["mass_ratio"]]
    out["duration_s"] = g.t_end - g.t_start
    out["n_detectors"] = float(len({e.detector for e in g.events}))
    out["gain_ratio_min"] = min((r["gain_ratio"] for r in rows), default=HEALTHY_GAIN)
    out["T_disc_c_max"] = max((r["T_disc_c"] for r in rows), default=AMBIENT_C)
    out["mass_ratio_max"] = max(ratios, default=NOMINAL_MASS)
    out["n_shift_events"] = float(len(rows))
    zero = frozen = jumps = 0.0
    if channel is not None:
        x = df.loc[m, channel]
        lag = max(1, round(fs / cfg["sim"]["gps_rate_hz"])) if channel == "v_gps" else 1
        zero = longest_run(x == 0.0) / fs
        frozen = longest_run(x.diff(lag) == 0.0) / fs
        jname = f"jump_{channel}"
        if jname in zf:
            thr = detector_params(jname, cfg)["z_threshold"]
            jumps = float((zf.loc[m, jname].abs() > thr).sum())
    out["zero_run_s"], out["frozen_run_s"], out["n_jump_flagged"] = zero, frozen, jumps
    return {k: (0.0 if not np.isfinite(v) else float(v)) for k, v in out.items()}
