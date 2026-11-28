from __future__ import annotations

import numpy as np
import pandas as pd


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
