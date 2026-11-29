"""'Who's lying?' game. Reads app/data/game.json only: no engine, no model, no shap/sklearn."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import ui  # noqa: E402

from telltale import theme  # noqa: E402
from telltale.charts import incident_figure, shap_figure, window_figure  # noqa: E402
from telltale.schema import Incident  # noqa: E402

st.set_page_config(page_title="Who's lying? · Telltale", layout="centered")


@st.cache_data
def load_rounds() -> list[dict]:
    return json.loads((HERE / "data" / "game.json").read_text())["rounds"]


def main() -> None:
    rounds = load_rounds()
    i = st.session_state.setdefault("round", 0) % len(rounds)
    r = rounds[i]
    inc = Incident(**r["incident"])
    df = pd.DataFrame(r["window"])

    ui.chrome("Who's lying?")
    st.title("Who's lying?")
    st.caption(f"Round {i + 1} of {len(rounds)}")
    ui.source_line(r["source"])
    st.write(
        "The grey span is where redundant sensors stopped agreeing. "
        "Is a **sensor** lying, or did the **physics** change?"
    )
    st.plotly_chart(window_figure(df, inc.t_start, inc.t_end), width="stretch")

    guess = st.session_state.get(f"guess{i}")
    a, b = st.columns(2)
    if a.button("Sensor fault", disabled=guess is not None, width="stretch"):
        st.session_state[f"guess{i}"] = guess = "sensor"
    if b.button("Physical shift", disabled=guess is not None, width="stretch"):
        st.session_state[f"guess{i}"] = guess = "physical"
    if guess is None:
        return

    truth = r["truth_family"]
    (st.success if guess == truth else st.error)(
        f"{'Right' if guess == truth else 'Not quite'}: it was a "
        f"**{'sensor fault' if truth == 'sensor' else 'physical shift'}** "
        f"({r['truth_kind'].replace('_', ' ')})."
    )
    st.markdown(f'<div class="ex-head">{theme.verdict_html(truth)}</div>', unsafe_allow_html=True)
    engine = "agrees" if r["engine_correct"] else "got this one wrong"
    st.write(f"**Telltale {engine}:** {inc.rule_violated}")
    if r["hard_negative"]:
        st.caption("Hard case: brake fade and pressure-sensor drift both lower decel per bar.")
    if (fig := incident_figure(df, inc)) is not None:
        st.plotly_chart(fig, width="stretch")
    if (fig := shap_figure(inc)) is not None:
        st.plotly_chart(fig, width="stretch")
    if st.button("Next round"):
        st.session_state["round"] = i + 1
        st.rerun()


main()
