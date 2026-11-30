"""Shared app chrome: theme CSS, the case bar and the page links (no ML imports)."""

from __future__ import annotations

import streamlit as st

from telltale import theme
from telltale.charts import (
    fingerprint_figure,
    incident_figure,
    replay_figure,
    replay_series,
    shap_figure,
    speed_figure,
    verdict_strip_figure,
)

PAGES = [("/", "Inspector"), ("/Whos_lying", "Who's lying?"), ("/Your_data", "Your data")]


def chrome(active: str) -> None:
    """Theme, case bar and page links. Plain links: they keep working on a phone and in tests."""
    links = "".join(
        f'<a href="{href}" target="_self"{" aria-current=page" if label == active else ""}>'
        f"{label}</a>"
        for href, label in PAGES
    )
    st.markdown(
        f"<style>{theme.css()}{theme.app_css()}</style>"
        f'<div class="bar">Telltale · incident docket</div><nav class="appnav">{links}</nav>',
        unsafe_allow_html=True,
    )


def source_line(source: str) -> None:
    note = {
        "real": "real signals, injected faults",
        "uploaded": "your file, rules only, no expected band, nothing stored",
    }.get(source, "simulated bike, injected faults")
    st.markdown(
        f'<div class="case"><span class="badge">source: {source}</span>'
        f'<span class="muted">{note}</span></div>',
        unsafe_allow_html=True,
    )


def verdict_panel(inc) -> None:
    sensor = inc.family == "sensor"
    what = (
        f"the {inc.channel} sensor is lying ({inc.kind.replace('_', ' ')})"
        if sensor
        else f"the vehicle changed ({inc.kind.replace('_', ' ')})"
    )
    st.markdown(
        f'<div class="ex-head"><span class="exid">EX-{inc.id}</span>'
        f"{theme.verdict_html(inc.family)}"
        f'<span class="exid">{inc.t_start:.1f}–{inc.t_end:.1f} s</span></div>'
        f'<div class="headline">{what[0].upper() + what[1:]}</div>',
        unsafe_allow_html=True,
    )


def render_case(df, result, key: str) -> None:
    """One run: source label, speed chart, strip, exhibits (shared by Inspector and Your data)."""
    source_line(result.meta.source)

    st.plotly_chart(speed_figure(df, result), width="stretch")
    if result.incidents:
        st.plotly_chart(verdict_strip_figure(result), width="stretch")
    if not result.incidents:
        st.success("Nothing flagged: every redundant channel agrees.")
        return

    inc = st.radio(
        "Exhibit",
        result.incidents,
        format_func=lambda i: (
            f"EX-{i.id} · {theme.verdict_label(i.family).lower()} · {i.kind.replace('_', ' ')} · "
            f"{i.t_start:.1f}–{i.t_end:.1f} s"
        ),
        horizontal=True,
    )
    st.subheader("Why was this flagged?")
    verdict_panel(inc)
    st.write(f"**Rule violated:** {inc.rule_violated}")
    if inc.confidence is not None:
        st.caption(f"model score {inc.confidence:.2f} (not a calibrated probability)")
    if (fig := fingerprint_figure(result, inc)) is not None:
        st.markdown("**Which cross-checks fired** (dark = fired; the odd one out is the liar)")
        st.plotly_chart(fig, width="stretch")
    if (series := replay_series(result, inc)) is not None:
        pad = 4.0
        lo, hi = inc.t_start - pad, inc.t_end + pad
        st.markdown("**Replay the cross-check**: drag to watch it cross the line")
        t_now = st.slider(
            "Time (s)",
            float(max(lo, 0.0)),
            float(hi),
            float(max(lo, 0.0)),
            0.5,
            key=f"t{key}{inc.id}",
        )
        st.plotly_chart(replay_figure(series, inc, t_now, pad), width="stretch")
    if (fig := incident_figure(df, inc)) is not None:
        st.markdown("**Measured vs what it should have read** (grey: 90% conformal band)")
        st.plotly_chart(fig, width="stretch")
    if (fig := shap_figure(inc)) is not None:
        st.markdown("**What drove this call**")
        st.plotly_chart(fig, width="stretch")
