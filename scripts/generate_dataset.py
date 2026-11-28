"""Writes sample runs (data/samples/) and the seeded train/cal/test dataset (data/generated/)."""

from pathlib import Path

import numpy as np

from telltale.io import load_config, save_run
from telltale.schema import RunMeta
from telltale.sim.faults import inject_dropout
from telltale.sim.scenarios import SPLITS, build_run, named_run
from telltale.sim.vehicle import simulate_stop

SEED = 1
CONFIG = Path(__file__).resolve().parents[1] / "config" / "bike_sensors.yaml"


def make_run(seed: int = SEED):
    """M1 sample: constant-decel stop with a front-wheel dropout."""
    rng = np.random.default_rng(seed)
    df = simulate_stop(rng)
    df, fault = inject_dropout(df, "v_front", t_start=5.0, t_end=6.5)
    meta = RunMeta(
        id="run01", title="Run 01: front wheel-speed dropout", source="synthetic", seed=seed
    )
    return df, meta, [fault]


def main() -> None:
    cfg = load_config(CONFIG)
    samples = Path("data/samples")
    df, meta, faults = make_run()
    save_run(df, meta, faults, samples / "run01.parquet")
    for name in ("run04", "run09"):
        df, meta, faults = named_run(name, cfg)
        save_run(df, meta, faults, samples / f"{name}.parquet")
    n = 0
    for split, seeds in SPLITS.items():
        for seed in seeds:
            df, meta, faults = build_run(seed, cfg)
            save_run(df, meta, faults, Path("data/generated") / split / f"run{seed:03d}.parquet")
            n += 1
    print(f"wrote 3 samples to {samples}/ and {n} runs to data/generated/")


if __name__ == "__main__":
    main()
