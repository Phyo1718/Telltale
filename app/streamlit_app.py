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
    ui.render_case(df, result, key=pick)


main()
