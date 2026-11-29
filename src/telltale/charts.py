"""All Plotly figures. The report (and later the app) build charts only here."""

from __future__ import annotations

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


def window_figure(df: pd.DataFrame, t_start: float, t_end: float) -> go.Figure:
    """Game question view: all channels in a window, flagged span shaded, no verdict."""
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
        fig.add_vrect(
            x0=t_start, x1=t_end, fillcolor=theme.MUTED, opacity=0.14, line_width=0, row=row, col=1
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
