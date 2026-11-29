"""Small, decimated slices of a run around a time span, for game rounds and the error page."""

from __future__ import annotations

import pandas as pd

CHANNELS = ("v_front", "v_rear", "v_gps", "p_brake", "T_disc")
MAX_POINTS = 240  # per channel, keeps the JSON small


def window(df: pd.DataFrame, t0: float, t1: float, pad_s: float = 6.0) -> dict:
    d = df[(df.t >= t0 - pad_s) & (df.t <= t1 + pad_s)]
    d = d.iloc[:: max(1, len(d) // MAX_POINTS)]
    return {c: [round(float(x), 3) for x in d[c]] for c in ("t", *CHANNELS) if c in d}
