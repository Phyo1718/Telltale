"""Event-level benchmark of the engine against injected ground truth.

`evaluate()` is pure (labels + results in, numbers out). `main()` does the I/O: it reads the
generated test runs, runs the engine and writes site/benchmark.{json,md}.
Numbers in the README must come from here (`make bench`) or CI, never be typed by hand.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import typer

from telltale import engine
from telltale.io import load_config, load_run
from telltale.schema import AnalysisResult, InjectedFault

IOU_MIN = 0.5
SENSOR_FAMILY, PHYSICAL_FAMILY = "sensor", "physical"


def truth_label(f: InjectedFault) -> str:
    """Kind label used for scoring. Any drift on the pressure sensor is the same signature as the
    fade hard negative (an offset on p_brake), so both score under one label."""
    return pred_label(f.kind, f.channel)


def pred_label(kind: str, channel: str) -> str:
    """Pressure-sensor drift is its own class: it is the hard negative for brake fade."""
    return "pressure_drift" if kind == "drift" and channel == "p_brake" else kind


def iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def match(result: AnalysisResult, faults: list[InjectedFault]) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by IoU (highest first), keeping pairs with IoU >= IOU_MIN."""
    pairs = sorted(
        (
            (iou(i.t_start, i.t_end, f.t_start, f.t_end), a, b)
            for a, i in enumerate(result.incidents)
            for b, f in enumerate(faults)
        ),
        reverse=True,
    )
    used_i: set[int] = set()
    used_f: set[int] = set()
    out = []
    for v, a, b in pairs:
        if v < IOU_MIN:
            break
        if a not in used_i and b not in used_f:
            used_i.add(a)
            used_f.add(b)
            out.append((a, b))
    return out


def macro_f1(truth: list[str], pred: list[str]) -> tuple[float, dict[str, float]]:
    labels = sorted(set(truth))
    f1 = {}
    for k in labels:
        tp = sum(t == k and p == k for t, p in zip(truth, pred, strict=True))
        fp = sum(t != k and p == k for t, p in zip(truth, pred, strict=True))
        fn = sum(t == k and p != k for t, p in zip(truth, pred, strict=True))
        f1[k] = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return (float(np.mean(list(f1.values()))) if f1 else 0.0), f1


def evaluate(runs: list[tuple[AnalysisResult, list[InjectedFault]]]) -> dict:
    tp = fp = fn = 0
    delays: list[float] = []
    truth: list[str] = []
    pred: list[str] = []
    fam_ok = fam_n = ch_ok = ch_n = 0
    fp_clean: list[int] = []
    by_kind: dict[str, Counter] = {}
    any_overlap = any_n = 0
    for result, faults in runs:
        pairs = match(result, faults)
        tp += len(pairs)
        fp += len(result.incidents) - len(pairs)
        fn += len(faults) - len(pairs)
        if not faults:
            fp_clean.append(len(result.incidents))
        matched_f = {b for _, b in pairs}
        for b, f in enumerate(faults):
            c = by_kind.setdefault(truth_label(f), Counter())
            c["n"] += 1
            c["detected"] += b in matched_f
            any_n += 1
            any_overlap += any(
                min(i.t_end, f.t_end) > max(i.t_start, f.t_start) for i in result.incidents
            )
        for a, b in pairs:
            i, f = result.incidents[a], faults[b]
            delays.append(i.t_start - f.t_start)
            truth.append(truth_label(f))
            pred.append(pred_label(i.kind, i.channel))
            fam_n += 1
            fam_ok += i.family == f.family
            if f.family == SENSOR_FAMILY:
                ch_n += 1
                ch_ok += i.channel == f.channel
    kinds = sorted(set(truth) | set(pred))
    confusion = {
        t: {p: sum(a == t and b == p for a, b in zip(truth, pred, strict=True)) for p in kinds}
        for t in sorted(set(truth))
    }
    f1, per_kind = macro_f1(truth, pred)
    return {
        "n_runs": len(runs),
        "n_clean_runs": len(fp_clean),
        "n_faults": tp + fn,
        "detection": {
            "iou_min": IOU_MIN,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "recall_any_overlap": any_overlap / any_n if any_n else 0.0,
            "median_delay_s": float(np.median(delays)) if delays else None,
            "false_incidents_per_clean_run": float(np.mean(fp_clean)) if fp_clean else None,
            "false_incidents_per_run": fp / len(runs) if runs else None,
            "by_kind": {
                k: {"n": c["n"], "recall": c["detected"] / c["n"]}
                for k, c in sorted(by_kind.items())
            },
        },
        "classification_on_matched": {
            "n": fam_n,
            "family_accuracy": fam_ok / fam_n if fam_n else 0.0,
            "sensor_channel_accuracy": ch_ok / ch_n if ch_n else 0.0,
            "kind_macro_f1": f1,
            "kind_f1": per_kind,
            "confusion": confusion,
        },
    }


def to_markdown(rep: dict, method: str) -> str:
    d, c = rep["detection"], rep["classification_on_matched"]
    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    lines = [
        f"# Benchmark ({method})",
        "",
        f"Source: synthetic. {rep['n_runs']} held-out test runs ({rep['n_clean_runs']} clean), "
        f"{rep['n_faults']} injected faults. Generated by `make bench`; do not edit by hand.",
        "",
        "## Detection (event level)",
        f"- Precision / recall at IoU >= {d['iou_min']}: "
        f"{pct(d['precision'])} / {pct(d['recall'])}",
        f"- Recall with any overlap: {pct(d['recall_any_overlap'])}",
        f"- Median detection delay: {d['median_delay_s']:.2f} s"
        if d["median_delay_s"] is not None
        else "- Median detection delay: n/a",
        f"- False incidents per clean run: {d['false_incidents_per_clean_run']}",
        "",
        "Physical faults only show while braking, and a hot disc stays faded after the injected "
        "window ends, so their incidents are wider or narrower than the label: they lose at IoU "
        "but are seen with any overlap. The IoU protocol is kept as fixed in DECISIONS.md.",
        "",
        "| Fault | n | Recall (IoU) |",
        "|---|---|---|",
        *[f"| {k} | {v['n']} | {pct(v['recall'])} |" for k, v in d["by_kind"].items()],
        "",
        f"## Classification (on {c['n']} matched incidents)",
        f"- Sensor vs physical accuracy: {pct(c['family_accuracy'])}",
        f"- Sensor channel accuracy: {pct(c['sensor_channel_accuracy'])}",
        f"- Fault-type macro-F1: {c['kind_macro_f1']:.2f}",
        "",
        "Confusion (rows: truth, columns: predicted). `pressure_drift` is the hard negative for "
        "`brake_fade`.",
        "",
    ]
    cols = sorted({p for row in c["confusion"].values() for p in row})
    lines += ["| truth \\ pred | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for t, row in c["confusion"].items():
        lines.append(f"| {t} | " + " | ".join(str(row[p]) for p in cols) + " |")
    return "\n".join(lines) + "\n"


app = typer.Typer(add_completion=False)


@app.command()
def main(
    data: Path = Path("data/generated/test"),
    out: Path = Path("site"),
    config: Path = Path("config/bike_sensors.yaml"),
    method: str = "rule baseline",
) -> None:
    cfg = load_config(config)
    runs = []
    for p in sorted(data.glob("*.parquet")):
        df, meta = load_run(p)
        labels = json.loads(p.with_suffix(".labels.json").read_text())
        faults = [InjectedFault(**f) for f in labels["faults"]]
        runs.append((engine.analyze(df, meta, cfg), faults))
    rep = evaluate(runs)
    rep["method"] = method
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(rep, indent=2))
    (out / "benchmark.md").write_text(to_markdown(rep, method))
    typer.echo(f"wrote {out / 'benchmark.md'} and benchmark.json ({rep['n_runs']} runs)")


if __name__ == "__main__":
    app()
