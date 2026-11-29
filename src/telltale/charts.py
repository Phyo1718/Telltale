"""All Plotly figures. The report (and later the app) build charts only here."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from telltale import theme
from telltale.schema import AnalysisResult, Incident

MAX_POINTS = 5000


def _decimate(df: pd.DataFrame) -> pd.DataFrame:
    # Plain striding is enough while runs are short; min-max decimation comes with long runs.
    step = max(1, len(df) // MAX_POINTS)
    return df.iloc[::step]


def speed_figure(df: pd.DataFrame, result: AnalysisResult) -> go.Figure:
    d = _decimate(df)
    fig = go.Figure()
    fig.add_scatter(
        x=d.t, y=d.v_front, name="v_front", line={"width": 1.5, "color": theme.SERIES["v_front"]}
    )
    fig.add_scatter(
        x=d.t,
        y=d.v_rear,
        name="v_rear",
        line={"width": 1.5, "dash": "dash", "color": theme.SERIES["v_rear"]},
    )
    if "v_gps" in d:
        fig.add_scatter(
            x=d.t, y=d.v_gps, name="v_gps", line={"width": 1.2, "color": theme.SERIES["v_gps"]}
        )
    for inc in result.incidents:
        fig.add_vrect(
            x0=inc.t_start,
            x1=inc.t_end,
            fillcolor=theme.SENSOR,
            opacity=0.12,
            line_width=0,
            annotation_text=f"EX-{inc.id} {inc.kind}",
            annotation_position="top left",
        )
    fig.update_layout(
        xaxis_title="time (s)",
        yaxis_title="speed (m/s)",
        margin={"l": 50, "r": 10, "t": 60, "b": 40},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom"},
        template="plotly_white",
        font={"family": theme.SANS, "color": theme.INK},
    )
    return fig


_SPEED = {"v_front", "v_rear", "v_gps"}
_SENSOR, _PHYSICAL = theme.SENSOR, theme.PHYSICAL
_CARD = {
    "margin": {"l": 48, "r": 8, "t": 64, "b": 36},
    "legend": {"orientation": "h", "y": 1.02, "yanchor": "bottom"},
    "template": "plotly_white",
    "font": {"family": theme.SANS, "color": theme.INK},
    "height": 300,
    "dragmode": False,  # one-finger drag must scroll the page on a phone, not pan the chart
}


def incident_figure(df: pd.DataFrame, inc: Incident) -> go.Figure | None:
    """Measured channel vs the expected line and its conformal band around one incident."""
    exp = inc.expected
    ch = exp["channel"] if exp else inc.channel
    if ch not in df.columns:
        return None
    pad = max(2.0, 0.25 * (inc.t_end - inc.t_start))
    d = df[(df.t >= inc.t_start - pad) & (df.t <= inc.t_end + pad)]
    if d.empty:
        return None
    d = _decimate(d)
    color = _SENSOR if inc.family == "sensor" else _PHYSICAL
    fig = go.Figure()
    if exp:
        t = list(exp["t"])
        fig.add_scatter(x=t, y=exp["hi"], line={"width": 0}, showlegend=False, hoverinfo="skip")
        fig.add_scatter(
            x=t,
            y=exp["lo"],
            line={"width": 0},
            fill="tonexty",
            fillcolor=theme.BAND,
            name="expected band (90%)",
            hoverinfo="skip",
        )
        fig.add_scatter(
            x=t, y=exp["mean"], name="should have read", line={"color": theme.INK, "dash": "dash"}
        )
    if not exp:  # rules only: no model band, so show the redundant sensors instead
        for other in ("v_front", "v_rear", "v_gps"):
            if other != ch and ch in _SPEED and other in df.columns:
                fig.add_scatter(
                    x=d.t, y=d[other], name=other, line={"color": "#667085", "width": 1.2}
                )
    fig.add_scatter(x=d.t, y=d[ch], name=f"{ch} measured", line={"color": color, "width": 1.8})
    fig.add_vrect(x0=inc.t_start, x1=inc.t_end, fillcolor=color, opacity=0.10, line_width=0)
    fig.update_layout(xaxis_title="time (s)", yaxis_title=ch, **_CARD)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def shap_figure(inc: Incident, top: int = 5) -> go.Figure | None:
    """Top SHAP values of the winning label's model (positive pushes towards the verdict)."""
    if not inc.shap:
        return None
    items = sorted(inc.shap.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top][::-1]
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in items],
            y=[k for k, _ in items],
            orientation="h",
            marker_color=[theme.HEALTHY if v >= 0 else "#b54708" for _, v in items],
        )
    )
    fig.update_layout(
        xaxis_title="SHAP value (towards ← against | for →)",
        **{**_CARD, "height": 60 + 38 * len(items), "margin": {"l": 130, "r": 8, "t": 8, "b": 40}},
    )
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def window_figure(df: pd.DataFrame, t_start: float, t_end: float, shade: bool = True) -> go.Figure:
    """All channels in a window, the flagged span shaded (unless `shade` is off), no verdict."""
    panels = [
        ("speed (m/s)", [c for c in ("v_front", "v_rear", "v_gps") if c in df]),
        ("brake (bar)", [c for c in ("p_brake",) if c in df]),
        ("disc (°C)", [c for c in ("T_disc",) if c in df]),
    ]
    panels = [p for p in panels if p[1]]
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.06)
    for row, (title, cols) in enumerate(panels, 1):
        for c in cols:
            fig.add_scatter(
                x=df.t,
                y=df[c],
                name=c,
                line={"width": 1.5, "color": theme.SERIES[c]},
                row=row,
                col=1,
            )
        fig.update_yaxes(title_text=title, row=row, col=1, fixedrange=True)
        if shade:
            fig.add_vrect(
                x0=t_start,
                x1=t_end,
                fillcolor=theme.MUTED,
                opacity=0.14,
                line_width=0,
                row=row,
                col=1,
            )
    fig.update_xaxes(title_text="time (s)", row=len(panels), col=1, fixedrange=True)
    fig.update_layout(
        **{
            **_CARD,
            "height": 120 + 150 * len(panels),
            "margin": {"l": 56, "r": 8, "t": 24, "b": 36},
        }
    )
    return fig


_PREFIX = {"r_": "", "var_": "noise ", "jump_": "spike "}
_NICE = {
    "front_rear_mps": "front vs rear",
    "front_gps_mps": "front vs gps",
    "rear_gps_mps": "rear vs gps",
    "imu_mps2": "imu vs speed",
    "pressure_rest_bar": "pressure at rest",
    "disc_model_c": "disc model",
}


def residual_label(name: str) -> str:
    """Plain-language row label for a residual (`var_v_front` -> `noise v_front`)."""
    for pre, word in _PREFIX.items():
        if name.startswith(pre):
            rest = name[len(pre) :]
            return word + _NICE.get(rest, rest)
    return name


def _run_end(result: AnalysisResult) -> float:
    tr = result.residual_trace
    return (
        float(tr["t"][-1]) if tr.get("t") else max((i.t_end for i in result.incidents), default=1)
    )


def verdict_strip_figure(result: AnalysisResult) -> go.Figure:
    """One thin timeline: every incident at its true duration. Sensor solid, physical hatched."""
    fig = go.Figure()
    for inc in result.incidents:
        sensor = inc.family == "sensor"
        fig.add_bar(
            x=[max(inc.t_end - inc.t_start, 0.3)],
            base=[inc.t_start],
            y=[""],
            orientation="h",
            marker={
                "color": theme.SENSOR if sensor else theme.PHYSICAL,
                "pattern": {"shape": "" if sensor else "/", "fgcolor": "#ffffff", "size": 6},
                "line": {"color": theme.SENSOR if sensor else theme.PHYSICAL, "width": 2},
            },
            name=f"EX-{inc.id} {'sensor' if sensor else 'physical'}: {inc.kind.replace('_', ' ')}",
            hovertemplate=(
                f"EX-{inc.id} {inc.kind}<br>{inc.t_start:.1f}–{inc.t_end:.1f} s<extra></extra>"
            ),
            text=f"EX-{inc.id}",
            textposition="inside",
            insidetextanchor="middle",
        )
    fig.update_layout(
        **{**_CARD, "height": 110, "margin": {"l": 50, "r": 10, "t": 8, "b": 36}},
        barmode="overlay",
        showlegend=False,
        xaxis_title="time (s)  ·  solid = sensor fault, hatched = physical shift",
    )
    fig.update_xaxes(range=[0, _run_end(result)], fixedrange=True)
    fig.update_yaxes(visible=False, fixedrange=True)
    return fig


def fingerprint_figure(result: AnalysisResult, inc: Incident) -> go.Figure | None:
    """Which cross-checks fired, per time bin, around one incident. Dark = |z| above threshold."""
    tr = result.residual_trace
    if not tr.get("t"):
        return None
    pad = max(3.0, 0.5 * (inc.t_end - inc.t_start))
    t = np.asarray(tr["t"])
    sel = (t >= inc.t_start - pad) & (t <= inc.t_end + pad)
    if not sel.any():
        return None
    names = list(tr["z"])
    ratio = {
        n: np.array([np.nan if v is None else v for v in tr["z"][n]])[sel] / tr["threshold"][n]
        for n in names
    }
    fired = {
        n: bool(np.nanmax(ratio[n][(t[sel] >= inc.t_start) & (t[sel] <= inc.t_end)]) > 1)
        if ((t[sel] >= inc.t_start) & (t[sel] <= inc.t_end)).any()
        else False
        for n in names
    }
    order = sorted(names, key=lambda n: (not fired[n], n))
    fig = go.Figure(
        go.Heatmap(
            x=t[sel],
            y=[residual_label(n) for n in order],
            z=[np.minimum(ratio[n], 3.0) for n in order],
            zmin=0,
            zmax=3,
            colorscale=[[0, "#f2f4f7"], [0.333, "#d0d5dd"], [0.334, theme.INK], [1, theme.INK]],
            showscale=False,
            xgap=1,
            ygap=2,
            hovertemplate="%{y}<br>%{x:.1f} s<br>|z| / threshold = %{z:.1f}<extra></extra>",
        )
    )
    color = theme.SENSOR if inc.family == "sensor" else theme.PHYSICAL
    fig.add_vrect(
        x0=inc.t_start, x1=inc.t_end, line={"color": color, "width": 2}, fillcolor="rgba(0,0,0,0)"
    )
    fig.update_layout(
        **{**_CARD, "height": 70 + 20 * len(order), "margin": {"l": 130, "r": 8, "t": 8, "b": 40}},
        xaxis_title="time (s)  ·  dark = this cross-check fired",
    )
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(autorange="reversed", fixedrange=True)
    return fig


def replay_series(result: AnalysisResult, inc: Incident) -> dict | None:
    """The series to replay for an incident: its strongest cross-check, or the brake-gain events."""
    tr = result.residual_trace
    dets = {k: v for k, v in inc.evidence.get("detectors", {}).items() if k in tr.get("z", {})}
    if dets:
        name = max(dets, key=lambda k: abs(dets[k]))
        z = [np.nan if v is None else v for v in tr["z"][name]]
        return {
            "kind": "residual",
            "label": residual_label(name),
            "t": tr["t"],
            "y": z,
            "threshold": tr["threshold"][name],
        }
    ev = [e for e in result.regime_trace if e["t_end"] >= inc.t_start - 30]
    if inc.evidence.get("detectors", {}).get("regime_gain") is not None and ev:
        return {
            "kind": "regime",
            "label": "brake gain per brake event (1.0 = spec)",
            "t": [round((e["t_start"] + e["t_end"]) / 2, 2) for e in result.regime_trace],
            "y": [e["gain_ratio"] for e in result.regime_trace],
            "shift": [bool(e["shift"]) for e in result.regime_trace],
            "threshold": None,
        }
    return None


def first_crossing(series: dict, t0: float, t1: float) -> float | None:
    """First time in [t0, t1] the replayed residual is above its threshold (or a gain event is
    flagged as a shift)."""
    for i, t in enumerate(series["t"]):
        if t < t0 or t > t1:
            continue
        if series["kind"] == "residual" and series["y"][i] > series["threshold"]:
            return float(t)
        if series["kind"] == "regime" and series["shift"][i]:
            return float(t)
    return None


def replay_figure(series: dict, inc: Incident, t_now: float, pad: float = 4.0) -> go.Figure:
    """Reveal the series up to `t_now`: the visitor watches it cross the line."""
    color = theme.SENSOR if inc.family == "sensor" else theme.PHYSICAL
    lo, hi = inc.t_start - pad, inc.t_end + pad
    t = np.asarray(series["t"], dtype=float)
    y = np.asarray(series["y"], dtype=float)
    seen = (t >= lo) & (t <= min(t_now, hi))
    fig = go.Figure()
    if series["kind"] == "residual":
        fig.add_scatter(
            x=t[seen],
            y=np.maximum(y[seen], 0.3),
            mode="lines",
            name=series["label"],
            line={"color": theme.INK, "width": 2},
        )
        fig.add_hline(
            y=series["threshold"],
            line={"color": color, "dash": "dash", "width": 2},
            annotation_text="threshold",
            annotation_position="top left",
        )
        ytitle = f"|z| (log scale): {series['label']}"
    else:
        shift = np.asarray(series["shift"])
        fig.add_scatter(
            x=t[seen],
            y=y[seen],
            mode="lines+markers",
            name=series["label"],
            line={"color": theme.INK, "width": 2},
            marker={
                "size": 10,
                "symbol": ["circle-open" if s else "circle" for s in shift[seen]],
                "line": {"width": 2, "color": color},
            },
        )
        ytitle = series["label"]
    cross = first_crossing(series, lo, hi)
    if cross is not None and cross <= t_now:
        fig.add_vline(
            x=cross,
            line={"color": color, "width": 2},
            annotation_text="crossed",
            annotation_position="top",
        )
    fig.update_layout(**{**_CARD, "height": 280}, xaxis_title="time (s)", yaxis_title=ytitle)
    fig.update_xaxes(range=[lo, hi], fixedrange=True)
    ymax = float(np.nanmax(y[(t >= lo) & (t <= hi)])) if ((t >= lo) & (t <= hi)).any() else 1.0
    if series["kind"] == "residual":
        # Log scale: a dropout reaches |z| of hundreds, which would flatten the threshold line.
        top = max(ymax, series["threshold"]) * 1.5
        fig.update_yaxes(type="log", range=[np.log10(0.3), np.log10(top)], fixedrange=True)
    else:
        fig.update_yaxes(range=[0, ymax * 1.1], fixedrange=True)
    return fig


def error_figure(df: pd.DataFrame, error: dict) -> go.Figure:
    """One benchmark error: engine window shaded, injected fault outlined (dashed)."""
    inc, f = error["incident"], error["fault"]
    span = inc or f
    fig = window_figure(df, span["t_start"], span["t_end"], shade=inc is not None)
    if f:
        color = theme.SENSOR if f["family"] == "sensor" else theme.PHYSICAL
        fig.add_vrect(
            x0=f["t_start"],
            x1=f["t_end"],
            line={"color": color, "width": 2, "dash": "dash"},
            fillcolor="rgba(0,0,0,0)",
            row="all",
            col=1,
        )
    return fig
