import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from telltale import engine, io
from telltale.game import make_rounds, select_rounds
from telltale.gameplay import N_PER_GAME, deal, tally
from telltale.sim.scenarios import SPLITS, build_run

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "app/pages/1_Whos_lying.py"
CFG = io.load_config(ROOT / "config/bike_sensors.yaml")


def _build_script():
    spec = importlib.util.spec_from_file_location("build_game", ROOT / "scripts/build_game.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rounds_use_the_label_overlapping_the_incident():
    df, meta, faults = build_run(4, CFG, plan=None)
    res = engine.analyze(df, meta, CFG, None)
    for r in make_rounds(df, faults, res):
        f = next(f for f in faults if f.family == r["truth_family"])
        assert r["incident"]["t_end"] >= f.t_start
        assert set(r["window"]) >= {"t", "v_front"}
        assert len(r["window"]["t"]) <= 2 * 240


def test_select_is_seeded_and_covers_kinds():
    rounds = [{"truth_kind": k, "i": i} for i, k in enumerate("aabbbcdd")]
    a = select_rounds(rounds, 4, np.random.default_rng(0))
    b = select_rounds(rounds, 4, np.random.default_rng(0))
    assert a == b and {r["truth_kind"] for r in a} == set("abcd")


def test_game_json_is_current_and_test_seeds_only():
    """Committed game.json equals a rebuild (make game), and every round is a test seed."""
    doc = json.loads((ROOT / "app/data/game.json").read_text())
    assert doc["rounds"]
    assert all(r["seed"] in SPLITS["test"] for r in doc["rounds"])
    mod = _build_script()
    # Every stored round must be reproduced by a rebuild of its seed (verdicts, not floats).
    fresh = mod.collect(sorted({r["seed"] for r in doc["rounds"]}))

    def key(r):
        i = r["incident"]
        return (r["run_id"], r["truth_kind"], i["family"], i["kind"], round(i["t_start"], 2))

    assert {key(r) for r in doc["rounds"]} <= {key(r) for r in fresh}


def _pool():
    return json.loads((ROOT / "app/data/game.json").read_text())["rounds"]


def test_deal_is_seeded_has_a_hard_negative_and_no_repeats():
    pool = _pool()
    for d in range(20):
        hand = deal(pool, d)
        assert hand == deal(pool, d)
        assert len(hand) == N_PER_GAME
        assert len({(r["run_id"], r["incident"]["t_start"]) for r in hand}) == N_PER_GAME
        assert any(r["hard_negative"] for r in hand)
    assert deal(pool, 0) != deal(pool, 1)


def test_tally_counts_family_matches():
    hand = [
        {"run_id": "a", "truth_family": "sensor", "truth_kind": "stuck", "engine_correct": True},
        {
            "run_id": "b",
            "truth_family": "physical",
            "truth_kind": "brake_fade",
            "engine_correct": False,
        },
    ]
    t = tally(hand, ["sensor", "sensor"])
    assert (t["n"], t["you"], t["engine"]) == (2, 1, 1)


def test_pool_is_big_enough_and_test_seeds_only():
    pool = _pool()
    assert len(pool) >= 2 * N_PER_GAME and sum(r["hard_negative"] for r in pool) >= 3
    assert all(r["seed"] in SPLITS["test"] for r in pool)


def test_five_rounds_playable_end_to_end_with_score_and_replay():
    hand = deal(_pool(), 0)
    at = AppTest.from_file(str(GAME), default_timeout=30).run()
    assert not at.exception
    guesses = []
    for step, r in enumerate(hand):
        shown = " ".join(m.value for m in at.markdown)
        assert "Telltale agrees" not in shown and "got this one wrong" not in shown
        assert f"Round {step + 1} of {N_PER_GAME}" in " ".join(c.value for c in at.caption)
        guess = "sensor" if step % 2 == 0 else "physical"  # alternate, right or wrong
        guesses.append(guess)
        at.button(key=f"{guess[0]}{step}").click().run()
        assert not at.exception
        shown = " ".join(m.value for m in at.markdown)
        assert r["incident"]["rule_violated"] in shown  # reveal equals the stored verdict
        verdict = " ".join(m.value for m in [*at.success, *at.error])
        assert r["truth_kind"].replace("_", " ") in verdict
        at.button(key=f"next{step}").click().run()
        assert not at.exception
    t = tally(hand, guesses)
    assert f"You {t['you']} of {N_PER_GAME} · Telltale {t['engine']} of {N_PER_GAME}" in " ".join(
        s.value for s in at.subheader
    )
    at.button[0].click().run()  # play again: a new, different deal
    assert not at.exception and at.session_state["deal"] == 1 and at.session_state["step"] == 0
    assert deal(_pool(), 1) != hand


def test_game_page_does_not_import_ml_stack():
    code = (
        "import sys; from streamlit.testing.v1 import AppTest;"
        f"AppTest.from_file('{GAME}', default_timeout=30).run();"
        "bad=[m for m in ('shap','sklearn','telltale.engine') if m in sys.modules];"
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
