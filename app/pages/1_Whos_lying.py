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
from telltale.gameplay import deal, tally  # noqa: E402
from telltale.schema import Incident  # noqa: E402

st.set_page_config(page_title="Who's lying? · Telltale", layout="centered")
SIDE = {"sensor": "sensor fault", "physical": "physical shift"}


@st.cache_data
def load_pool() -> list[dict]:
    return json.loads((HERE / "data" / "game.json").read_text())["rounds"]


def new_game(deal_no: int) -> None:
    st.session_state.update(deal=deal_no, step=0, guesses=[])


def play_again() -> None:
    new_game(st.session_state["deal"] + 1)


def question(hand: list[dict], step: int) -> None:
    r = hand[step]
    inc = Incident(**r["incident"])
    df = pd.DataFrame(r["window"])
    st.caption(f"Round {step + 1} of {len(hand)}")
    ui.source_line(r["source"])
    st.write(
        "The grey span is where redundant sensors stopped agreeing. "
        "Is a **sensor** lying, or did the **physics** change?"
    )
    st.plotly_chart(window_figure(df, inc.t_start, inc.t_end), width="stretch")

    guesses = st.session_state["guesses"]
    answered = len(guesses) > step
    guess = guesses[step] if answered else None
    a, b = st.columns(2)
    clicked = None
    if a.button("Sensor fault", disabled=answered, width="stretch", key=f"s{step}"):
        clicked = "sensor"
    if b.button("Physical shift", disabled=answered, width="stretch", key=f"p{step}"):
        clicked = "physical"
    if clicked:
        guesses.append(clicked)
        st.rerun()
    if not answered:
        return

    truth = r["truth_family"]
    (st.success if guess == truth else st.error)(
        f"{'Right' if guess == truth else 'Not quite'}: it was a **{SIDE[truth]}** "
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
    last = step + 1 == len(hand)
    if st.button("See your score" if last else "Next round", key=f"next{step}"):
        st.session_state["step"] = step + 1
        st.rerun()


def summary(hand: list[dict]) -> None:
    t = tally(hand, st.session_state["guesses"])
    st.subheader(f"You {t['you']} of {t['n']} · Telltale {t['engine']} of {t['n']}")
    st.caption(
        "Telltale's count is on these rounds only and counts sensor-vs-physical, not the fault "
        "type. It is not the benchmark: the benchmark page has the numbers from all held-out runs."
    )
    for row in t["rows"]:
        mark = "right" if row["you_right"] else "missed"
        hard = " · hard case" if row["hard"] else ""
        st.write(
            f"- **{row['run_id']}** · {row['truth_kind'].replace('_', ' ')} "
            f"({SIDE[row['truth_family']]}) · you said {SIDE[row['guess']]}: {mark}{hard}"
        )
    st.button("Play again with a new deal", on_click=play_again, width="stretch")


def main() -> None:
    if "deal" not in st.session_state:
        new_game(0)
    hand = deal(load_pool(), st.session_state["deal"])
    ui.chrome("Who's lying?")
    st.title("Who's lying?")
    step = st.session_state["step"]
    if step < len(hand):
        question(hand, step)
    else:
        summary(hand)


main()
