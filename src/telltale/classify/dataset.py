"""Labelled incident features from seeded simulator runs (training and evaluation)."""

from __future__ import annotations

import pandas as pd

from telltale import engine
from telltale.benchmark import truth_label
from telltale.classify import features
from telltale.classify.rules import candidate_channel
from telltale.sim.scenarios import build_run


def labelled_rows(seeds, cfg: dict) -> pd.DataFrame:
    """One row per candidate incident that overlaps an injected fault (the label).

    Candidates that overlap no fault are false incidents and carry no label, so they are skipped.
    A candidate overlapping several faults takes the one it overlaps most.
    """
    rows = []
    for seed in seeds:
        df, meta, faults = build_run(seed, cfg)
        c = engine.candidates(df, cfg)
        for g in c.groups:
            ov = [
                (min(g.t_end, f.t_end) - max(g.t_start, f.t_start), f)
                for f in faults
                if min(g.t_end, f.t_end) > max(g.t_start, f.t_start)
            ]
            if not ov:
                continue
            f = max(ov, key=lambda x: x[0])[1]
            feats = features.extract(g, df, c.zf, c.trace, cfg, candidate_channel(g))
            rows.append({**feats, "seed": seed, "family": f.family, "kind": truth_label(f)})
    return pd.DataFrame(rows)
