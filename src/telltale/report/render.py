from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape
from plotly.offline import get_plotlyjs

from telltale import theme
from telltale.charts import (
    fingerprint_figure,
    incident_figure,
    shap_figure,
    speed_figure,
    verdict_strip_figure,
)
from telltale.schema import AnalysisResult

_env = Environment(
    loader=PackageLoader("telltale.report", "templates"), autoescape=select_autoescape()
)
_env.globals.update(theme_css=theme.css(), verdict_html=theme.verdict_html)
_CFG = {"displayModeBar": False, "responsive": True}


def page_links(runs: list[dict], has_bench: bool = False) -> list[dict]:
    pages = [{"href": f"{r['name']}.html", "label": r["label"]} for r in runs]
    if has_bench:
        pages.append({"href": "benchmark.html", "label": "Benchmark"})
    return pages


def dossier_html(df: pd.DataFrame, result: AnalysisResult, pages: list[dict] | None = None) -> str:
    """One offline page. plotly.js is inlined once, before any chart; no CDN."""

    def to_html(fig) -> str | None:
        if fig is None:
            return None
        return fig.to_html(full_html=False, include_plotlyjs=False, config=_CFG)

    overview = to_html(speed_figure(df, result))
    cards = [
        {
            "inc": i,
            "signal": to_html(incident_figure(df, i)),
            "shap": to_html(shap_figure(i)),
            "fingerprint": to_html(fingerprint_figure(result, i)),
        }
        for i in result.incidents
    ]
    return _env.get_template("dossier.html.j2").render(
        result=result,
        cards=cards,
        overview=overview,
        strip=to_html(verdict_strip_figure(result)) if result.incidents else None,
        pages=pages or [],
        plotlyjs=get_plotlyjs(),
    )


def render_report(df: pd.DataFrame, result: AnalysisResult, out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dossier_html(df, result), encoding="utf-8")
    return out


def _inline(s: str) -> str:
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(s, quote=False))


def md_to_html(md: str) -> str:
    """Tiny converter for the subset benchmark.md uses: #-headings, bullets, tables, text."""
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            rows = [r for r in rows if not all(set(c) <= {"-"} for c in r)]
            head, body = rows[0], rows[1:]
            t = "<tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr>"
            t += "".join(
                "<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body
            )
            out.append(f'<div class="scroll"><table>{t}</table></div>')
            continue
        if m := re.match(r"(#{1,3}) (.*)", line):
            n = len(m.group(1))
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
        elif line.startswith("- "):
            out.append(f"<ul><li>{_inline(line[2:])}</li></ul>")
        elif line.strip():
            out.append(f"<p>{_inline(line)}</p>")
        i += 1
    return "\n".join(out).replace("</ul>\n<ul>", "\n")


def simple_page(name: str, **ctx) -> str:
    return _env.get_template(name).render(**ctx)
