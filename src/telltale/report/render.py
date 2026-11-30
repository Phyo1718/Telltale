from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
from jinja2 import Environment, PackageLoader, select_autoescape
from plotly.offline import get_plotlyjs

from telltale import theme
from telltale.charts import (
    error_figure,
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
ERRORS_PAGE = "what-it-got-wrong.html"
_TYPE = {
    "missed": "Missed",
    "misclassified": "Wrong kind",
    "false_alarm": "False alarm",
}
_CFG = {"displayModeBar": False, "responsive": True}


def page_links(runs: list[dict], has_bench: bool = False, has_errors: bool = False) -> list[dict]:
    pages = [{"href": f"{r['name']}.html", "label": r["label"]} for r in runs]
    if has_bench:
        pages.append({"href": "benchmark.html", "label": "Benchmark"})
    if has_errors:
        pages.append({"href": ERRORS_PAGE, "label": "What it got wrong"})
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


def _say(inc: dict | None) -> str:
    return f"{inc['family']} / {inc['kind'].replace('_', ' ')} on {inc['channel']}" if inc else ""


def error_cards(errors: list[dict]) -> list[dict]:
    """Plain-language fields for each benchmark error: what was true, what the engine said, and
    what misled it. Everything comes from the stored error record, nothing is invented."""
    from telltale.charts import residual_label

    cards = []
    for n, e in enumerate(errors, 1):
        f, inc = e["fault"], e["incident"]
        truth = (
            f"{f['kind'].replace('_', ' ')} on {f['channel']} ({f['family']}), "
            f"{f['t_start']:.1f}-{f['t_end']:.1f} s"
            if f
            else "No fault was injected here."
        )
        if e["type"] == "missed" and inc is None:
            said = "Nothing flagged in this window."
            parts = []
            if e["closest_call"]:
                c = e["closest_call"]
                parts.append(
                    f"Closest cross-check: {residual_label(c['residual'])} reached "
                    f"{c['ratio']:.2f} of its threshold."
                )
            if f["family"] == "physical":
                parts.append("Physical faults only show while braking (a known limit).")
            misled = " ".join(parts) or "No cross-check came close."
        elif e["type"] == "missed":
            said = f"{_say(inc)}, but the window overlaps the fault too little (IoU {e['iou']})."
            misled = f"Found something here, scored as a miss at IoU 0.5. {inc['rule_violated']}"
        else:
            said = _say(inc)
            top = sorted(inc["shap"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:2]
            shap = (
                " Biggest SHAP drivers: " + ", ".join(f"{k} {v:+.2f}" for k, v in top)
                if top
                else ""
            )
            misled = inc["rule_violated"] + shap
        df = pd.DataFrame(e["window"])
        cards.append(
            {
                "n": n,
                "type": e["type"],
                "label": _TYPE[e["type"]],
                "run_id": e["run_id"],
                "truth": truth,
                "said": said,
                "family": inc["family"] if inc else None,
                "misled": misled,
                "chart": error_figure(df, e).to_html(
                    full_html=False, include_plotlyjs=False, config=_CFG
                ),
            }
        )
    return cards


def errors_html(errors: list[dict], by_type: dict, pages: list[dict] | None = None) -> str:
    return _env.get_template("errors.html.j2").render(
        cards=error_cards(errors),
        by_type=by_type,
        labels=_TYPE,
        pages=pages or [],
        plotlyjs=get_plotlyjs(),
    )
