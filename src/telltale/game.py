"""Rounds for the "Who's lying?" game. Pure: builds dicts from a run, its labels and its result."""

from __future__ import annotations

import numpy as np
import pandas as pd

from telltale.benchmark import pred_label, truth_label
from telltale.schema import AnalysisResult, InjectedFault

GAME_VERSION = 1
PAD_S = 6.0  # seconds of context shown around the flagged window
MAX_POINTS = 240  # per channel, keeps game.json small
CHANNELS = ("v_front", "v_rear", "v_gps", "p_brake", "T_disc")
# the hard negative from the benchmark: both lower decel per bar, only the sensor side lies
HARD = {"pressure_drift", "brake_fade"}


def _window(df: pd.DataFrame, t0: float, t1: float) -> dict:
    d = df[(df.t >= t0 - PAD_S) & (df.t <= t1 + PAD_S)]
    d = d.iloc[:: max(1, len(d) // MAX_POINTS)]
    return {c: [round(float(x), 3) for x in d[c]] for c in ("t", *CHANNELS) if c in d}


def _overlap(a0: float, a1: float, f: InjectedFault) -> float:
    return max(0.0, min(a1, f.t_end) - max(a0, f.t_start))


def make_rounds(
    df: pd.DataFrame, faults: list[InjectedFault], result: AnalysisResult
) -> list[dict]:
    """One round per incident that overlaps a labelled fault (that fault is the truth)."""
    out = []
    for inc in result.incidents:
        best = max(faults, key=lambda f: _overlap(inc.t_start, inc.t_end, f), default=None)
        if best is None or _overlap(inc.t_start, inc.t_end, best) <= 0:
            continue
        truth = truth_label(best)
        pred = pred_label(inc.kind, inc.channel)
        out.append(
            {
                "run_id": result.meta.id,
                "source": result.meta.source,
                "seed": result.meta.seed,
                "truth_family": best.family,
                "truth_kind": truth,
                "engine_correct": inc.family == best.family,
                "hard_negative": truth in HARD or pred in HARD,
                "incident": result.to_dict()["incidents"][result.incidents.index(inc)],
                "window": _window(df, inc.t_start, inc.t_end),
            }
        )
    return out


def select_rounds(
    rounds: list[dict], n: int, rng: np.random.Generator, min_hard: int = 0
) -> list[dict]:
    """n rounds: min_hard hard negatives, then one per truth kind (variety), then random fill.

    Seeded, order shuffled."""
    pool = list(rounds)
    rng.shuffle(pool)
    picked = [r for r in pool if r.get("hard_negative")][:min_hard]
    seen = {r["truth_kind"] for r in picked}
    for r in pool:
        if r["truth_kind"] not in seen:
            seen.add(r["truth_kind"])
            picked.append(r)
    rest = [r for r in pool if r not in picked]
    picked = (picked + rest)[:n]
    rng.shuffle(picked)
    return picked


def to_document(rounds: list[dict]) -> dict:
    return {"version": GAME_VERSION, "rounds": rounds}
