"""Trains the GBT on seeded simulator runs and writes models/classifier.joblib + conformal.json.

Training seeds: the train split (0-99) plus `model.extra_train_seeds` (outside every split).
Calibration seeds (100-139) only set the conformal band; test seeds (140-199) are never used.
Same seeds -> same model.
"""

import json
from pathlib import Path

import pandas as pd

from telltale import uncertainty
from telltale.classify.dataset import labelled_rows
from telltale.classify.model import Bundle
from telltale.io import load_config, save_model
from telltale.sim.scenarios import SPLITS, build_run

CONFIG = Path(__file__).resolve().parents[1] / "config" / "bike_sensors.yaml"
MODELS = Path(__file__).resolve().parents[1] / "models"
OUT = MODELS / "classifier.joblib"


def train(cfg: dict) -> tuple[Bundle, pd.DataFrame]:
    lo, hi = cfg["model"]["extra_train_seeds"]
    seeds = [*SPLITS["train"], *range(lo, hi)]
    assert not set(seeds) & {*SPLITS["cal"], *SPLITS["test"]}, "leakage: train seeds overlap eval"
    rows = labelled_rows(seeds, cfg)
    meta = {"seed", "family", "kind"}
    X = rows[[c for c in rows.columns if c not in meta]]
    bundle = Bundle.fit(X, rows["family"], rows["kind"], cfg["model"]["gbt"], cfg["model"]["seed"])
    return bundle, rows


def main() -> None:
    cfg = load_config(CONFIG)
    bundle, rows = train(cfg)
    cal = [build_run(seed, cfg)[0::2] for seed in SPLITS["cal"]]  # (df, faults), calibration only
    bundle.conformal = uncertainty.calibrate(cal, cfg)
    save_model(bundle, OUT)
    (MODELS / "conformal.json").write_text(json.dumps(bundle.conformal, indent=2) + "\n")
    counts = rows.groupby(["family", "kind"]).size().to_dict()
    print(f"trained on {len(rows)} labelled incidents from {rows['seed'].nunique()} runs: {counts}")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
