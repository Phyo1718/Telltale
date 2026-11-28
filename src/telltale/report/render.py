from __future__ import annotations

from pathlib import Path

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape

from telltale.charts import speed_figure
from telltale.schema import AnalysisResult


def render_report(df: pd.DataFrame, result: AnalysisResult, out: str | Path) -> Path:
    """Single offline HTML file: plotly.js is inlined, no CDN."""
    env = Environment(
        loader=PackageLoader("telltale.report", "templates"), autoescape=select_autoescape()
    )
    chart = speed_figure(df, result).to_html(full_html=False, include_plotlyjs=True)
    html = env.get_template("dossier.html.j2").render(result=result, chart=chart)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
