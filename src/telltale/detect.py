from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from telltale import residuals


def windows(
    t: pd.Series, z: pd.Series, z_threshold: float, min_duration_s: float, merge_gap_s: float
) -> list[tuple[float, float]]:
    """Flag |z| > threshold, merge close flags, drop short blips. Returns [(t_start, t_end)]."""
    tt = t.to_numpy()
    flagged = np.flatnonzero(np.abs(z.to_numpy()) > z_threshold)
    if flagged.size == 0:
        return []
    out: list[list[float]] = []
    for i in flagged:
        if out and tt[i] - out[-1][1] <= merge_gap_s:
            out[-1][1] = tt[i]
        else:
            out.append([tt[i], tt[i]])
    return [(a, b) for a, b in out if b - a >= min_duration_s]


class Event(NamedTuple):
    """One detector's flagged window."""

    detector: str
    t_start: float
    t_end: float
    peak_z: float  # signed z at the largest |z| inside the window


class Group(NamedTuple):
    """Events from several detectors that overlap in time: one candidate incident."""

    t_start: float
    t_end: float
    events: list[Event]


def detect_events(t: pd.Series, resid: pd.DataFrame, cfg: dict) -> list[Event]:
    """Robust-z every residual with its own scale floor and threshold, then window it."""
    base = cfg["detect"]
    events: list[Event] = []
    for name in resid.columns:
        p = {**base, **cfg["detectors"].get(name, {})}
        z = residuals.robust_z(resid[name], p.get("sigma_floor", 1e-6))
        for a, b in windows(t, z, p["z_threshold"], p["min_duration_s"], p["merge_gap_s"]):
            zz = z[(t >= a) & (t <= b)]
            events.append(Event(name, float(a), float(b), float(zz.iloc[zz.abs().argmax()])))
    return sorted(events, key=lambda e: e.t_start)


def group_events(events: list[Event], gap_s: float) -> list[Group]:
    """Merge events whose windows overlap or sit within `gap_s` of each other."""
    groups: list[Group] = []
    for e in events:  # already sorted by t_start
        if groups and e.t_start - groups[-1].t_end <= gap_s:
            g = groups[-1]
            groups[-1] = Group(g.t_start, max(g.t_end, e.t_end), [*g.events, e])
        else:
            groups.append(Group(e.t_start, e.t_end, [e]))
    return groups
