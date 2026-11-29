"""Game session logic: deal a hand of rounds and score it. Light on purpose: no engine, no ML."""

from __future__ import annotations

import numpy as np

N_PER_GAME = 5


def deal(pool: list[dict], deal_no: int, n: int = N_PER_GAME) -> list[dict]:
    """n distinct rounds for deal number `deal_no`, at least one hard negative, order shuffled.

    The deal number is the seed, so the same deal always gives the same rounds."""
    rng = np.random.default_rng(deal_no)
    hard = [i for i, r in enumerate(pool) if r.get("hard_negative")]
    if not hard or len(pool) < n:
        raise ValueError("pool needs at least n rounds and one hard negative")
    first = int(rng.choice(hard))
    rest = [i for i in range(len(pool)) if i != first]
    picks = [first, *[int(i) for i in rng.choice(rest, size=n - 1, replace=False)]]
    rng.shuffle(picks)
    return [pool[i] for i in picks]


def tally(hand: list[dict], guesses: list[str]) -> dict:
    """Player vs engine over the rounds played. Truth is the injected fault's family."""
    rows = [
        {
            "run_id": r["run_id"],
            "truth_family": r["truth_family"],
            "truth_kind": r["truth_kind"],
            "guess": g,
            "you_right": g == r["truth_family"],
            "engine_right": bool(r["engine_correct"]),
            "hard": bool(r.get("hard_negative")),
        }
        for r, g in zip(hand, guesses, strict=False)
    ]
    return {
        "n": len(rows),
        "you": sum(x["you_right"] for x in rows),
        "engine": sum(x["engine_right"] for x in rows),
        "rows": rows,
    }
