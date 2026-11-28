"""All Plotly figures. The report (and later the app) build charts only here."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from telltale.schema import AnalysisResult

MAX_POINTS = 5000


def _decimate(df: pd.DataFrame) -> pd.DataFrame:
    # Plain striding is enough while runs are short; min-max decimation comes with long runs.
    step = max(1, len(df) // MAX_POINTS)
    return df.iloc[::step]


def speed_figure(df: pd.DataFrame, result: AnalysisResult) -> go.Figure:
    d = _decimate(df)
    fig = go.Figure()
    fig.add_scatter(x=d.t, y=d.v_front, name="v_front", line={"width": 1.5})
    fig.add_scatter(x=d.t, y=d.v_rear, name="v_rear", line={"width": 1.5})
    for inc in result.incidents:
        fig.add_vrect(
            x0=inc.t_start,
            x1=inc.t_end,
            fillcolor="crimson",
            opacity=0.15,
            line_width=0,
            annotation_text=f"#{inc.id} {inc.kind}",
            annotation_position="top left",
        )
    fig.update_layout(
        xaxis_title="time (s)",
        yaxis_title="speed (m/s)",
        margin={"l": 50, "r": 10, "t": 30, "b": 40},
        legend={"orientation": "h"},
        template="plotly_white",
    )
    return fig
