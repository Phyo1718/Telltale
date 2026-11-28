"""The only analysis path. Pure: no I/O, no printing."""

from __future__ import annotations

import pandas as pd

from telltale import detect, residuals
from telltale.schema import AnalysisResult, Incident, RunMeta


def analyze(df: pd.DataFrame, meta: RunMeta, config: dict) -> AnalysisResult:
    cfg = config["detect"]
    z = residuals.robust_z(residuals.front_minus_rear(df))
    spans = detect.windows(
        df["t"], z, cfg["z_threshold"], cfg["min_duration_s"], cfg["merge_gap_s"]
    )
    # M1: every flagged window is labelled a front-sensor dropout. Classification arrives in M3.
    incidents = [
        Incident(
            id=i + 1,
            t_start=round(a, 3),
            t_end=round(b, 3),
            channel="v_front",
            family="sensor",
            kind="dropout",
            confidence=None,
            rule_violated="Front and rear wheel speed must agree while the vehicle is rolling.",
        )
        for i, (a, b) in enumerate(spans)
    ]
    return AnalysisResult(
        meta=meta,
        incidents=incidents,
        residual_summary={"max_abs_z": round(float(z.abs().max()), 2), "n_samples": len(df)},
    )
