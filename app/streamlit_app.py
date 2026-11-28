"""Replay Inspector. Reads precomputed results only: no engine, no model, no shap/sklearn."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))  # charts/schema import only pandas + plotly

from telltale.charts import incident_figure, shap_figure, speed_figure  # noqa: E402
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
    st.title("Telltale: sensor fault or physics?")
    pick = st.selectbox("Scenario", names, format_func=lambda n: load(n)[1].meta.title)
    df, result = load(pick)
    st.caption(
        f"source: **{result.meta.source}** · "
        + (
            "real signals, injected faults"
            if result.meta.source == "real"
            else "simulated bike, injected faults"
        )
    )

    st.plotly_chart(speed_figure(df, result), width="stretch")
    if not result.incidents:
        st.success("Nothing flagged: every redundant channel agrees.")
        return

    inc = st.radio(
        "Flagged window",
        result.incidents,
        format_func=lambda i: (
            f"#{i.id} {i.kind.replace('_', ' ')} · {i.t_start:.1f}–{i.t_end:.1f} s"
        ),
        horizontal=True,
    )
    st.subheader("Why was this flagged?")
    sensor = inc.family == "sensor"
    (st.error if sensor else st.info)(
        f"**{'SENSOR FAULT' if sensor else 'PHYSICAL SHIFT'}**: "
        + (
            f"the {inc.channel} sensor is lying ({inc.kind.replace('_', ' ')})"
            if sensor
            else f"the vehicle changed ({inc.kind.replace('_', ' ')})"
        )
    )
    st.write(f"**Rule violated:** {inc.rule_violated}")
    if inc.confidence is not None:
        st.caption(f"model score {inc.confidence:.2f} (not a calibrated probability)")
    if (fig := incident_figure(df, inc)) is not None:
        st.markdown("**Measured vs what it should have read** (grey: 90% conformal band)")
        st.plotly_chart(fig, width="stretch")
    if (fig := shap_figure(inc)) is not None:
        st.markdown("**What drove this call**")
        st.plotly_chart(fig, width="stretch")


main()
