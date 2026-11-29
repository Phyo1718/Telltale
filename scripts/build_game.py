"""Writes app/data/game.json: rounds from test-seed runs only, analysed with the GBT."""

import json
from pathlib import Path

import numpy as np

from telltale import engine, io
from telltale.game import make_rounds, select_rounds, to_document
from telltale.sim.scenarios import SPLITS, build_run

ROOT = Path(__file__).resolve().parents[1]
N_ROUNDS = 12  # the pool a hand of 5 is dealt from
MIN_HARD = 3
GAME_SEED = 0


def collect(seeds=None) -> list[dict]:
    """Every candidate round from the given seeds (default: all test seeds)."""
    cfg = io.load_config(ROOT / "config" / "bike_sensors.yaml")
    bundle = io.load_model(ROOT / "models" / "classifier.joblib")
    rounds = []
    for s in seeds if seeds is not None else SPLITS["test"]:
        df, meta, faults = build_run(s, cfg)
        rounds += make_rounds(df, faults, engine.analyze(df, meta, cfg, bundle))
    return rounds


def build(n: int = N_ROUNDS, seed: int = GAME_SEED) -> dict:
    return to_document(select_rounds(collect(), n, np.random.default_rng(seed), MIN_HARD))


def main() -> None:
    out = ROOT / "app" / "data" / "game.json"
    doc = build()
    out.write_text(json.dumps(doc))
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} KB, {len(doc['rounds'])} rounds)")


if __name__ == "__main__":
    main()
