"""The only analysis path. Pure: no I/O, no printing."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import pandas as pd

from telltale import detect, regime, residuals, uncertainty
from telltale.classify import features, rules
from telltale.schema import AnalysisResult, Incident, RunMeta

if TYPE_CHECKING:  # sklearn only for type hints: the app and uploads run rules without it
    from telltale.classify.model import Bundle


class Candidates(NamedTuple):
    """Everything between raw channels and a verdict: shared by analyze() and training."""

    resid: pd.DataFrame
    zf: pd.DataFrame
    trace: list[dict]
    groups: list[detect.Group]
    n_events: int


def candidates(df: pd.DataFrame, config: dict) -> Candidates:
    resid = residuals.compute(df, config)
    events = detect.detect_events(df["t"], resid, config)
    trace: list[dict] = []
    if "p_brake" in residuals.channels(config):  # the brake-gain tracker needs the pressure
        trace = regime.track(df, config)
        for a, b in regime.shift_windows(trace, config["regime"]["max_extend_s"]):
            zs = [r["z"] for r in trace if r["shift"] and r["t_start"] >= a and r["t_end"] <= b]
            events.append(detect.Event(rules.REGIME, a, b, min(zs)))
    groups = detect.group_events(
        sorted(events, key=lambda e: e.t_start), config["residuals"]["incident_gap_s"]
    )
    return Candidates(resid, detect.z_frame(resid, config), trace, groups, len(events))


def _model_verdict(
    g: detect.Group, v: rules.Verdict, c: Candidates, df: pd.DataFrame, config: dict, model: Bundle
) -> tuple[rules.Verdict, float, dict]:
    """GBT family/kind. The channel still comes from the cross-checks (odd one out)."""
    ch = rules.candidate_channel(g)
    feats = features.extract(g, df, c.zf, c.trace, config, ch)
    p = model.predict(feats, top_k=config["model"]["shap_top_k"])
    evidence = {**v.evidence, "rule_verdict": f"{v.family}/{v.kind}"}
    if p.family == "physical":
        channel, kind = "brake", p.kind
    elif p.kind == "pressure_drift":  # the fade hard negative: a drift on the pressure sensor
        channel, kind = "p_brake", "drift"
    else:
        channel, kind = ch or v.channel, p.kind
        if channel == "brake":  # rules said physical but the model says sensor
            channel = "T_disc" if "r_disc_model_c" in {e.detector for e in g.events} else "v_front"
    out = rules.Verdict(channel, p.family, kind, rules.rule_text(kind, channel), evidence)
    return out, p.confidence, p.shap


def analyze(
    df: pd.DataFrame, meta: RunMeta, config: dict, model: Bundle | None = None
) -> AnalysisResult:
    """Without `model` the rule classifier decides. With one, the GBT decides family and kind."""
    if model is not None and set(residuals.channels(config)) != set(residuals.CHANNELS):
        raise ValueError(
            "the GBT is trained on the full bike channel set; use rules for this config"
        )
    c = candidates(df, config)
    incidents = []
    for i, g in enumerate(c.groups):
        v = rules.classify(g, df, c.resid, c.trace, config)
        confidence, shap_values, expected = None, {}, None
        if model is not None:
            v, confidence, shap_values = _model_verdict(g, v, c, df, config, model)
            if model.conformal:
                key = "brake" if v.family == "physical" else v.channel
                expected = uncertainty.band(df, config, key, model.conformal, g.t_start, g.t_end)
        incidents.append(
            Incident(
                id=i + 1,
                t_start=round(g.t_start, 3),
                t_end=round(g.t_end, 3),
                channel=v.channel,
                family=v.family,
                kind=v.kind,
                confidence=confidence,  # rules: None. GBT: model score, not calibrated
                rule_violated=v.rule_violated,
                evidence=v.evidence,
                shap=shap_values,
                expected=expected,
            )
        )
    peak = {k: round(float(c.zf[k].abs().max()), 1) for k in c.zf.columns}
    return AnalysisResult(
        meta=meta,
        incidents=incidents,
        residual_summary={"n_samples": len(df), "n_events": c.n_events, "max_abs_z": peak},
        regime_trace=c.trace,
        residual_trace=detect.pooled_trace(df["t"], c.zf, config),
    )
