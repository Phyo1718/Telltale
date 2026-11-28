from __future__ import annotations

import pandas as pd

from telltale.schema import InjectedFault


def inject_dropout(
    df: pd.DataFrame, channel: str, t_start: float, t_end: float
) -> tuple[pd.DataFrame, InjectedFault]:
    """Sensor reads 0 during [t_start, t_end). Returns a copy and the ground-truth label."""
    out = df.copy()
    out.loc[(out.t >= t_start) & (out.t < t_end), channel] = 0.0
    return out, InjectedFault("dropout", "sensor", channel, t_start, t_end)
