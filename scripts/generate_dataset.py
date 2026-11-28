"""Writes sample runs (data/samples/) and the seeded train/cal/test dataset (data/generated/)."""

from pathlib import Path

from telltale.io import load_config, save_run
from telltale.sim.scenarios import SPLITS, build_run, named_run

CONFIG = Path(__file__).resolve().parents[1] / "config" / "bike_sensors.yaml"


def make_run():
    """Golden run: run04, a front wheel-speed dropout at 40-44 s on an otherwise healthy bike."""
    return named_run("run04", load_config(CONFIG))


def main() -> None:
    cfg = load_config(CONFIG)
    samples = Path("data/samples")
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
