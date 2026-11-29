"""Shared app chrome: theme CSS, the case bar and the page links (no ML imports)."""

from __future__ import annotations

import streamlit as st

from telltale import theme

PAGES = [("/", "Inspector"), ("/Whos_lying", "Who's lying?")]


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
    note = (
        "real signals, injected faults" if source == "real" else "simulated bike, injected faults"
    )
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
