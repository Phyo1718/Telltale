"""Rule-based classifier: which channel, sensor or physical, and what kind. Baseline for the GBT.

Pure and readable on purpose: every verdict comes with the rule it applied, in plain English.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from telltale import residuals
from telltale.detect import Event, Group

PAIRS = {
    "r_front_rear_mps": ("v_front", "v_rear"),
    "r_front_gps_mps": ("v_front", "v_gps"),
    "r_rear_gps_mps": ("v_rear", "v_gps"),
}
SPEED = {"v_front", "v_rear", "v_gps"}
REGIME = "regime_gain"


@dataclass
class Verdict:
    channel: str
    family: str
    kind: str
    rule_violated: str
    evidence: dict


def _direct_channel(fired: dict[str, Event], restrict: set[str] | None = None) -> str | None:
    """Channel named by a per-channel detector (noise level, spike, pressure at rest)."""
    best: tuple[float, str] | None = None
    for name, e in fired.items():
        if name.startswith(("var_", "jump_")):
            ch = name.split("_", 1)[1]
        elif name == "r_pressure_rest_bar":
            ch = "p_brake"
        else:
            continue
        if restrict is not None and ch not in restrict:
            continue
        if best is None or abs(e.peak_z) > best[0]:
            best = (abs(e.peak_z), ch)
    return best[1] if best else None


def sensor_channel(fired: dict[str, Event]) -> str | None:
    """Odd one out among the speed sources, else a per-channel detector, else the IMU check."""
    votes = Counter(ch for d in fired if d in PAIRS for ch in PAIRS[d])
    odd = [ch for ch, n in votes.items() if n >= 2]
    if len(odd) == 1:
        return odd[0]
    if votes:  # one pair only: ambiguous, so prefer a per-channel detector on one of the two
        return _direct_channel(fired, set(votes)) or sorted(votes)[0]
    if "r_imu_mps2" in fired:
        # The IMU disagrees with the wheels, so it cannot be trusted as the brake-on reference
        # either: a pressure-at-rest alarm here is a side effect, not a pressure fault.
        return "a_imu"
    return _direct_channel(fired)


def _count_flagged(name: str, resid: pd.DataFrame, mask: pd.Series, cfg: dict) -> int:
    p = {**cfg["detect"], **cfg["detectors"].get(name, {})}
    z = residuals.robust_z(resid[name], p.get("sigma_floor", 1e-6))
    return int((z[mask].abs() > p["z_threshold"]).sum())


def longest_run(mask: pd.Series) -> int:
    """Length of the longest run of consecutive True values."""
    m = mask.to_numpy().astype(int)
    edges = np.flatnonzero(np.diff(np.r_[0, m, 0]))
    return int((edges[1::2] - edges[::2]).max()) if edges.size else 0


def sensor_kind(
    ch: str, g: Group, fired: dict[str, Event], df: pd.DataFrame, resid: pd.DataFrame, cfg: dict
) -> str:
    rc = cfg["classify"]
    m = (df["t"] >= g.t_start) & (df["t"] <= g.t_end)
    x = df.loc[m, ch]
    fs = cfg["sample_rate_hz"]
    # Runs, not fractions: the reported window is padded by the residual smoothing.
    if longest_run(x == 0.0) >= rc["min_flat_run_s"] * fs:
        return "dropout"
    lag = max(1, round(cfg["sample_rate_hz"] / cfg["sim"]["gps_rate_hz"])) if ch == "v_gps" else 1
    if longest_run(x.diff(lag) == 0.0) >= rc["min_flat_run_s"] * fs:
        return "stuck"
    jump = f"jump_{ch}"
    n_jump = _count_flagged(jump, resid, m, cfg) if jump in resid else 0
    if 0 < n_jump <= rc["max_spike_samples"]:
        return "spike"
    if n_jump > rc["max_spike_samples"] or f"var_{ch}" in fired:
        return "noise_burst"
    return "drift"


def physical_kind(rows: list[dict], fired: dict[str, Event], cfg: dict) -> str:
    """Fade = gain fell and the disc is hot. Slow re-acceleration = more mass, else worn brakes."""
    t_max = max(r["T_disc_c"] for r in rows)
    if "r_disc_model_c" in fired or t_max >= cfg["sim"]["brake"]["fade_onset_c"]:
        return "brake_fade"
    ratios = [r["mass_ratio"] for r in rows if r["mass_ratio"] == r["mass_ratio"]]  # drop NaN
    if ratios and max(ratios) >= cfg["classify"]["load_mass_ratio"]:
        return "load_change"
    return "brake_degradation"


RULES = {
    "dropout": "{ch} reads exactly zero while the redundant sources show the vehicle moving.",
    "stuck": "{ch} has no sample-to-sample noise: a working sensor always jitters.",
    "spike": "{ch} jumps by far more than the vehicle can change in one sample, then returns.",
    "noise_burst": "{ch} noise rises far above its normal level while the motion is unchanged.",
    "drift:speed": "{ch} slowly walks away from the other speed sources, which still agree.",
    "drift:a_imu": "IMU acceleration disagrees with the slope of the wheel speeds, which agree.",
    "drift:p_brake": "Brake pressure reads above zero when the bike is not braking: a sensor "
    "offset, not fade (the disc is not hot).",
    "drift:T_disc": "Disc temperature climbs beyond what the braking energy explains, while the "
    "brake gain is unchanged.",
    "brake_fade": "Deceleration per bar fell while the disc is above its fade temperature; every "
    "sensor still agrees.",
    "brake_degradation": "Deceleration per bar fell at normal disc temperature; every sensor "
    "still agrees.",
    "load_change": "Deceleration per bar fell and the bike also accelerates more slowly: the "
    "same forces move more mass.",
}


def rule_text(kind: str, ch: str) -> str:
    if kind == "drift":
        key = "drift:speed" if ch in SPEED else f"drift:{ch}"
        return RULES[key].format(ch=ch)
    return RULES[kind].format(ch=ch)


def shift_rows(g: Group, trace: list[dict]) -> list[dict]:
    """Regime-trace rows flagged as a shift that overlap the group."""
    return [r for r in trace if r["shift"] and r["t_start"] <= g.t_end and r["t_end"] >= g.t_start]


def candidate_channel(g: Group) -> str | None:
    """Sensor channel the cross-checks point to, or None when only the regime tracker fired.

    The disc-temperature check alone can only mean a sensor fault; with a gain drop it is fade.
    """
    sensorish = {e.detector: e for e in g.events if e.detector not in {REGIME, "r_disc_model_c"}}
    return sensor_channel(sensorish)


def evidence_of(g: Group, rows: list[dict]) -> dict:
    evidence: dict = {"detectors": {e.detector: round(e.peak_z, 1) for e in g.events}}
    if rows:
        evidence["gain_ratio_min"] = round(min(r["gain_ratio"] for r in rows), 3)
        evidence["T_disc_c_max"] = round(max(r["T_disc_c"] for r in rows), 1)
    return evidence


def classify(
    g: Group, df: pd.DataFrame, resid: pd.DataFrame, trace: list[dict], cfg: dict
) -> Verdict:
    fired = {e.detector: e for e in g.events}
    rows = shift_rows(g, trace)
    ch = candidate_channel(g)
    evidence = evidence_of(g, rows)
    if ch is None and rows:
        kind = physical_kind(rows, fired, cfg)
        return Verdict("brake", "physical", kind, rule_text(kind, "brake"), evidence)
    if ch is None:
        ch = "T_disc" if "r_disc_model_c" in fired else "v_front"
    kind = sensor_kind(ch, g, fired, df, resid, cfg)
    return Verdict(ch, "sensor", kind, rule_text(kind, ch), evidence)
