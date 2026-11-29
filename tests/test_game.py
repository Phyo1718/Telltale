import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from telltale import engine, io
from telltale.game import make_rounds, select_rounds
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


def test_game_page_plays_a_round_and_reveal_matches_stored_verdict():
    doc = json.loads((ROOT / "app/data/game.json").read_text())
    at = AppTest.from_file(str(GAME), default_timeout=30).run()
    assert not at.exception
    assert not any(
        "Telltale agrees" in m.value or "wrong" in m.value for m in at.markdown
    )  # verdict hidden before the guess
    at.button[0].click().run()
    assert not at.exception
    first = doc["rounds"][0]
    shown = " ".join(m.value for m in at.markdown)
    assert first["incident"]["rule_violated"] in shown
    verdict = " ".join(m.value for m in [*at.success, *at.error])
    assert first["truth_kind"].replace("_", " ") in verdict


def test_game_page_does_not_import_ml_stack():
    code = (
        "import sys; from streamlit.testing.v1 import AppTest;"
        f"AppTest.from_file('{GAME}', default_timeout=30).run();"
        "bad=[m for m in ('shap','sklearn','telltale.engine') if m in sys.modules];"
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
