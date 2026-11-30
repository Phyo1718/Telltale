"""Analyse your own run. Rules only, in memory: no GBT, no shap/sklearn, nothing stored."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import ui  # noqa: E402

from telltale.upload import LAYOUTS, MAX_BYTES, UploadError, analyze_upload  # noqa: E402

st.set_page_config(page_title="Your data · Telltale", layout="centered")
SAMPLE = HERE / "data" / "run04.parquet"


def run_analysis(name: str, data: bytes, layout: str) -> None:
    """Keep the result in this browser session only (session_state), never in a shared cache."""
    digest = hashlib.sha256(data + layout.encode()).hexdigest()
    if st.session_state.get("digest") == digest:
        return
    st.session_state.pop("case", None)
    st.session_state["digest"] = digest
    try:
        with st.spinner("Cross-checking your sensors..."):
            st.session_state["case"] = analyze_upload(name, data, layout)
        st.session_state.pop("error", None)
    except UploadError as exc:
        st.session_state["error"] = str(exc)


def main() -> None:
    ui.chrome("Your data")
    st.title("Try your own telemetry")
    st.write(
        "Upload one run and Telltale cross-checks its redundant sensors with the same rule "
        "engine as the Inspector. **Nothing is stored:** the file is analysed in memory and "
        "dropped when you close the tab. Please do not upload personal drives: GPS speed can "
        "reveal where you were."
    )
    layout = st.radio(
        "Sensor layout",
        list(LAYOUTS),
        format_func=lambda k: LAYOUTS[k][0],
        help="The layout decides which columns are required and which thresholds apply.",
    )
    st.caption(
        "Needs columns t (s, 50 Hz steps), v_front, v_rear, v_gps (m/s), a_imu (m/s²)"
        + (", p_brake (bar), T_disc (°C)." if layout == "bike" else ".")
        + f" CSV or Parquet, up to {MAX_BYTES // 1_000_000} MB."
    )
    up = st.file_uploader("Run file", type=["csv", "parquet"])
    if up is not None:
        run_analysis(up.name, up.getvalue(), layout)
    elif SAMPLE.exists() and st.button("No file? Try a sample run (simulated bike)"):
        run_analysis(SAMPLE.name, SAMPLE.read_bytes(), "bike")

    if err := st.session_state.get("error"):
        st.error(err)
    if case := st.session_state.get("case"):
        df, result = case
        st.caption("Uploaded, rules only: no expected band, no SHAP, no model score.")
        ui.render_case(df, result, key="uploaded")


main()
