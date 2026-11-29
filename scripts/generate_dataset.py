"""Writes sample runs (data/samples/) and the seeded train/cal/test dataset (data/generated/)."""

from pathlib import Path

import numpy as np

from telltale.io import load_config, load_run, save_run
from telltale.schema import RunMeta
from telltale.sim.scenarios import SPLITS, build_run, inject_sensor_faults, make_fault, named_run

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "bike_sensors.yaml"
CAR_CONFIG = ROOT / "config" / "car_comma.yaml"
CLEAN_REAL = ROOT / "data" / "samples" / "comma_clean.parquet"


def make_run():
    """Golden run: run04, a front wheel-speed dropout at 40-44 s on an otherwise healthy bike."""
    return named_run("run04", load_config(CONFIG))


def make_real_run():
    """Real comma2k19 signals (committed clean sample) with three injected sensor faults.

    Only sensor faults: the car has no brake channel to fault. Windows sit where the car moves."""
    cfg = load_config(CAR_CONFIG)
    df, _ = load_run(CLEAN_REAL)
    rng = np.random.default_rng(0)
    plan = [
        make_fault("dropout", 12.0, 16.0, cfg, rng, "v_front"),
        make_fault("drift", 24.0, 32.0, cfg, rng, "v_gps"),
        make_fault("stuck", 46.0, 52.0, cfg, rng, "v_rear"),
    ]
    df, faults = inject_sensor_faults(df, plan, cfg, rng)
    meta = RunMeta("run_comma", "Real car: injected sensor faults (comma2k19)", "real")
    return df, meta, faults


def main() -> None:
    cfg = load_config(CONFIG)
    samples = Path("data/samples")
    for name in ("run04", "run09"):
        df, meta, faults = named_run(name, cfg)
        save_run(df, meta, faults, samples / f"{name}.parquet")
    if CLEAN_REAL.exists():
        df, meta, faults = make_real_run()
        save_run(df, meta, faults, samples / "run_comma.parquet")
    n = 0
    for split, seeds in SPLITS.items():
        for seed in seeds:
            df, meta, faults = build_run(seed, cfg)
            save_run(df, meta, faults, Path("data/generated") / split / f"run{seed:03d}.parquet")
            n += 1
    print(f"wrote 3 samples to {samples}/ and {n} runs to data/generated/")


if __name__ == "__main__":
    main()
