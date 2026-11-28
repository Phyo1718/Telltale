"""M1: writes one deterministic sample run with a front-wheel dropout."""

from pathlib import Path

import numpy as np

from telltale.io import save_run
from telltale.schema import RunMeta
from telltale.sim.faults import inject_dropout
from telltale.sim.vehicle import simulate_stop

SEED = 1


def make_run(seed: int = SEED):
    rng = np.random.default_rng(seed)
    df = simulate_stop(rng)
    df, fault = inject_dropout(df, "v_front", t_start=5.0, t_end=6.5)
    meta = RunMeta(
        id="run01", title="Run 01: front wheel-speed dropout", source="synthetic", seed=seed
    )
    return df, meta, [fault]


if __name__ == "__main__":
    df, meta, faults = make_run()
    save_run(df, meta, faults, Path("data/samples/run01.parquet"))
    print("wrote data/samples/run01.parquet")
