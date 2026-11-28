from __future__ import annotations

import numpy as np
import pandas as pd


def front_minus_rear(df: pd.DataFrame) -> pd.Series:
    return df["v_front"] - df["v_rear"]


def robust_z(x: pd.Series) -> pd.Series:
    """Global median/MAD z-score (1.4826 makes MAD comparable to sigma).

    Global, not rolling: a dropout is a large sustained step and a rolling baseline would absorb it.
    """
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    return (x - med) / (1.4826 * max(mad, 1e-6))
