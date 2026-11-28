"""M1 simulator: a constant-deceleration stop with redundant wheel-speed sensors."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_stop(
    rng: np.random.Generator,
    v0_mps: float = 20.0,
    decel_mps2: float = 4.0,
    cruise_s: float = 3.0,
    rate_hz: int = 50,
    noise_mps: float = 0.05,
) -> pd.DataFrame:
    """Cruise at v0, brake at constant decel to standstill, then rest.

    Columns: t, v_front, v_rear.
    """
    brake_s = v0_mps / decel_mps2
    t = np.arange(0, cruise_s + brake_s + 2.0, 1 / rate_hz)
    v = np.where(t < cruise_s, v0_mps, np.maximum(v0_mps - decel_mps2 * (t - cruise_s), 0.0))
    return pd.DataFrame(
        {
            "t": t,
            "v_front": v + rng.normal(0, noise_mps, t.size),
            "v_rear": v + rng.normal(0, noise_mps, t.size),
        }
    )
