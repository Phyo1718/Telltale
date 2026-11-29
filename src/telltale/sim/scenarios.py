"""Scenarios, random fault plans and the seeded run builder."""

from __future__ import annotations

import numpy as np
import pandas as pd

from telltale.schema import InjectedFault, RunMeta
from telltale.sim import faults as F
from telltale.sim.vehicle import CHANNELS, Scenario, simulate

# Split by whole-run seed, never by window.
SPLITS = {"train": range(0, 100), "cal": range(100, 140), "test": range(140, 200)}

FAULT_KINDS = [
    "dropout",
    "stuck",
    "spike",
    "drift",
    "noise_burst",
    "pressure_drift",  # hard negative for brake fade
    "brake_fade",
    "brake_degradation",
    "load_change",
]


def split_of(seed: int) -> str:
    for name, r in SPLITS.items():
        if seed in r:
            return name
    raise ValueError(f"seed {seed} is outside every split")


def urban_scenario(rng: np.random.Generator, cfg: dict) -> Scenario:
    """Cruise with a brake event roughly every `brake_period_s`."""
    s = cfg["sim"]
    sc = s["scenario"]
    events, t = [], sc["brake_period_s"] / 2
    while t < s["duration_s"] - 6:
        events.append(
            (
                round(float(t), 2),
                round(float(rng.uniform(*sc["brake_duration_s"])), 2),
                round(float(rng.uniform(*sc["brake_pressure_bar"])), 2),
            )
        )
        t += sc["brake_period_s"] + rng.uniform(-1, 1) * sc["brake_period_jitter_s"]
    return Scenario(s["duration_s"], s["v_target_mps"], events)


def sensor_channel_scale(cfg: dict, channel: str) -> float:
    return cfg["faults"]["channel_scale"][channel]


def make_fault(
    kind: str,
    t_start: float,
    t_end: float,
    cfg: dict,
    rng: np.random.Generator,
    channel: str | None = None,
) -> dict:
    """A fault request: kind + window + resolved parameters (channel drawn from rng if None)."""
    fc = cfg["faults"]
    if kind == "pressure_drift":
        channel = "p_brake"
    elif kind in {"dropout", "stuck", "spike", "drift", "noise_burst"} and channel is None:
        channel = str(rng.choice(CHANNELS))
    return {"kind": kind, "channel": channel, "t_start": t_start, "t_end": t_end, "fc": fc}


def plan_faults(rng: np.random.Generator, cfg: dict) -> list[dict]:
    """0-3 non-overlapping fault requests, at most one per time slot."""
    fc = cfg["faults"]
    if rng.random() < fc["p_clean_run"]:
        return []
    plan = []
    for lo, hi in fc["slots_s"]:
        if rng.random() >= fc["p_fault_per_slot"]:
            continue
        dur = float(rng.uniform(*fc["duration_s"]))
        start = float(rng.uniform(lo + 2, hi - dur - 2))
        kind = str(rng.choice(FAULT_KINDS))
        plan.append(make_fault(kind, round(start, 2), round(start + dur, 2), cfg, rng))
    return plan


def _apply_sensor(df: pd.DataFrame, req: dict, cfg: dict, rng: np.random.Generator):
    k, ch, t0, t1, fc = req["kind"], req["channel"], req["t_start"], req["t_end"], req["fc"]
    scale = fc["channel_scale"].get(ch, 1.0)
    if k == "dropout":
        return F.inject_dropout(df, ch, t0, t1)
    if k == "stuck":
        return F.inject_stuck(df, ch, t0, t1)
    if k == "spike":
        return F.inject_spike(
            df, ch, t0, t1, fc["spike_magnitude_x"] * scale, fc["spike_count"], rng
        )
    if k == "drift":
        return F.inject_drift(df, ch, t0, t1, fc["drift_rate_x_per_s"] * scale)
    if k == "noise_burst":
        return F.inject_noise_burst(df, ch, t0, t1, fc["noise_burst_sigma_x"] * scale, rng)
    if k == "pressure_drift":
        return F.inject_pressure_drift(df, t0, t1, fc["drift_rate_x_per_s"] * scale)
    raise ValueError(f"unknown sensor fault {k}")


def inject_sensor_faults(
    df: pd.DataFrame, plan: list[dict], cfg: dict, rng: np.random.Generator
) -> tuple[pd.DataFrame, list[InjectedFault]]:
    """Apply sensor-fault requests to an existing run (e.g. real signals) and label them."""
    labels = []
    for r in plan:
        df, lab = _apply_sensor(df, r, cfg, rng)
        labels.append(lab)
    return df, sorted(labels, key=lambda f: f.t_start)


def _physical(req: dict) -> InjectedFault:
    k, t0, t1, fc = req["kind"], req["t_start"], req["t_end"], req["fc"]
    if k == "brake_fade":
        return F.physical_brake_fade(t0, t1, fc["fade_heat_mult"])
    if k == "brake_degradation":
        return F.physical_brake_degradation(t0, t1, fc["degradation_severity"])
    if k == "load_change":
        return F.physical_load_change(t0, t1, fc["load_change_delta"])
    raise ValueError(f"unknown physical fault {k}")


def build_run(
    seed: int,
    cfg: dict,
    plan: list[dict] | None = None,
    run_id: str | None = None,
    title: str | None = None,
) -> tuple[pd.DataFrame, RunMeta, list[InjectedFault]]:
    """Deterministic run: the seed fixes scenario, faults and noise (three independent streams)."""
    ss_scn, ss_plan, ss_sim, ss_flt = np.random.SeedSequence(seed).spawn(4)
    scenario = urban_scenario(np.random.default_rng(ss_scn), cfg)
    if plan is None:
        plan = plan_faults(np.random.default_rng(ss_plan), cfg)
    physical = [
        _physical(r)
        for r in plan
        if r["kind"] in {"brake_fade", "brake_degradation", "load_change"}
    ]
    df = simulate(np.random.default_rng(ss_sim), cfg, scenario, physical)
    flt_rng = np.random.default_rng(ss_flt)
    labels = list(physical)
    for r in plan:
        if r["kind"] in {"brake_fade", "brake_degradation", "load_change"}:
            continue
        df, lab = _apply_sensor(df, r, cfg, flt_rng)
        labels.append(lab)
    labels.sort(key=lambda f: f.t_start)
    rid = run_id or f"run{seed:03d}"
    meta = RunMeta(id=rid, title=title or f"Run {rid}", source="synthetic", seed=seed)
    return df, meta, labels


def named_run(name: str, cfg: dict):
    """Story runs for the dossier: #04 sensor dropout, #09 real brake fade."""
    if name == "run04":
        plan = [make_fault("dropout", 40.0, 44.0, cfg, np.random.default_rng(0), "v_front")]
        return build_run(4, cfg, plan, "run04", "Run 04: front wheel-speed dropout (sensor)")
    if name == "run09":
        plan = [make_fault("brake_fade", 38.0, 68.0, cfg, np.random.default_rng(0))]
        return build_run(9, cfg, plan, "run09", "Run 09: brake fade (physical)")
    raise ValueError(name)
