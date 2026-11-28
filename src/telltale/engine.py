"""The only analysis path. Pure: no I/O, no printing."""

from __future__ import annotations

import pandas as pd

from telltale import detect, regime, residuals
from telltale.classify import rules
from telltale.schema import AnalysisResult, Incident, RunMeta


def analyze(df: pd.DataFrame, meta: RunMeta, config: dict) -> AnalysisResult:
    resid = residuals.compute(df, config)
    events = detect.detect_events(df["t"], resid, config)
    trace = regime.track(df, config)
    for a, b in regime.shift_windows(trace, config["regime"]["max_extend_s"]):
        zs = [r["z"] for r in trace if r["shift"] and r["t_start"] >= a and r["t_end"] <= b]
        events.append(detect.Event(rules.REGIME, a, b, min(zs)))
    groups = detect.group_events(
        sorted(events, key=lambda e: e.t_start), config["residuals"]["incident_gap_s"]
    )
    incidents = []
    for i, g in enumerate(groups):
        v = rules.classify(g, df, resid, trace, config)
        incidents.append(
            Incident(
                id=i + 1,
                t_start=round(g.t_start, 3),
                t_end=round(g.t_end, 3),
                channel=v.channel,
                family=v.family,
                kind=v.kind,
                confidence=None,  # the rule baseline has no calibrated confidence; GBT adds it (M4)
                rule_violated=v.rule_violated,
                evidence=v.evidence,
            )
        )
    peak = {c: round(float(residuals.robust_z(resid[c]).abs().max()), 1) for c in resid.columns}
    return AnalysisResult(
        meta=meta,
        incidents=incidents,
        residual_summary={"n_samples": len(df), "n_events": len(events), "max_abs_z": peak},
        regime_trace=trace,
    )
