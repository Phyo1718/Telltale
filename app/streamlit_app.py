"""Replay Inspector. Reads precomputed results only: no engine, no model, no shap/sklearn."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))  # charts/schema import only pandas + plotly
sys.path.insert(0, str(HERE))

import ui  # noqa: E402

from telltale import theme  # noqa: E402
from telltale.charts import (  # noqa: E402
    fingerprint_figure,
    incident_figure,
    replay_figure,
    replay_series,
    shap_figure,
    speed_figure,
    verdict_strip_figure,
)
from telltale.schema import AnalysisResult  # noqa: E402

DATA = HERE / "data"

st.set_page_config(page_title="Telltale Inspector", layout="centered")


@st.cache_data
def load(name: str) -> tuple[pd.DataFrame, AnalysisResult]:
    df = pd.read_parquet(DATA / f"{name}.parquet")
    result = AnalysisResult.from_dict(json.loads((DATA / f"{name}.result.json").read_text()))
    return df, result


def main() -> None:
    names = sorted(p.name.removesuffix(".result.json") for p in DATA.glob("*.result.json"))
    if not names:
        st.error("No precomputed results in app/data. Run `make report`.")
        return
    ui.chrome("Inspector")
    st.title("Telltale: sensor fault or physics?")
    pick = st.selectbox("Case", names, format_func=lambda n: load(n)[1].meta.title)
    df, result = load(pick)
    ui.source_line(result.meta.source)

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
    ui.verdict_panel(inc)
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
            key=f"t{pick}{inc.id}",
        )
        st.plotly_chart(replay_figure(series, inc, t_now, pad), width="stretch")
    if (fig := incident_figure(df, inc)) is not None:
        st.markdown("**Measured vs what it should have read** (grey: 90% conformal band)")
        st.plotly_chart(fig, width="stretch")
    if (fig := shap_figure(inc)) is not None:
        st.markdown("**What drove this call**")
        st.plotly_chart(fig, width="stretch")


main()
