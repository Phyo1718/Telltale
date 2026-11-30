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

from telltale import engine, uncertainty
from telltale.io import load_config, load_model, load_run
from telltale.schema import AnalysisResult, InjectedFault
from telltale.windows import window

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


def _overlaps(i, f: InjectedFault) -> bool:
    return min(i.t_end, f.t_end) > max(i.t_start, f.t_start)


def _closest_call(result: AnalysisResult, f: InjectedFault) -> dict | None:
    """The cross-check that came nearest to firing inside a fault's window (|z| / threshold)."""
    tr = result.residual_trace
    if not tr.get("t"):
        return None
    t = np.asarray(tr["t"])
    sel = (t >= f.t_start) & (t <= f.t_end)
    if not sel.any():
        return None
    best = max(
        (
            (float(np.nanmax(np.array([np.nan if v is None else v for v in zs])[sel])), n)
            for n, zs in tr["z"].items()
        ),
        key=lambda x: x[0] / tr["threshold"][x[1]],
    )
    return {"residual": best[1], "ratio": round(best[0] / tr["threshold"][best[1]], 2)}


def collect_errors(result: AnalysisResult, faults: list[InjectedFault]) -> list[dict]:
    """Every miss under the IoU protocol: faults not matched, matched with the wrong family or
    kind, and incidents that overlap no fault at all. No data windows: main() attaches those."""
    pairs = match(result, faults)
    matched_f = {b for _, b in pairs}
    matched_i = {a for a, _ in pairs}
    meta = {"run_id": result.meta.id, "seed": result.meta.seed}
    incs = [{**d, "expected": None} for d in result.to_dict()["incidents"]]  # arrays are bulky
    out = []
    for b, f in enumerate(faults):
        if b in matched_f:
            continue
        near = [i for i in result.incidents if _overlaps(i, f)]
        i = max(near, key=lambda i: min(i.t_end, f.t_end) - max(i.t_start, f.t_start), default=None)
        out.append(
            {
                **meta,
                "type": "missed",
                "fault": f.__dict__,
                "incident": incs[result.incidents.index(i)] if i else None,
                "iou": round(iou(i.t_start, i.t_end, f.t_start, f.t_end), 2) if i else None,
                "closest_call": None if i else _closest_call(result, f),
            }
        )
    for a, b in pairs:
        i, f = result.incidents[a], faults[b]
        if i.family != f.family or pred_label(i.kind, i.channel) != truth_label(f):
            out.append(
                {
                    **meta,
                    "type": "misclassified",
                    "fault": f.__dict__,
                    "incident": incs[a],
                    "iou": round(iou(i.t_start, i.t_end, f.t_start, f.t_end), 2),
                    "closest_call": None,
                }
            )
    for a, i in enumerate(result.incidents):
        if a not in matched_i and not any(_overlaps(i, f) for f in faults):
            out.append(
                {
                    **meta,
                    "type": "false_alarm",
                    "fault": None,
                    "incident": incs[a],
                    "iou": None,
                    "closest_call": None,
                }
            )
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
    ov_truth: list[str] = []
    ov_pred: list[str] = []
    ov_fam = ov_ch = ov_ch_n = 0
    errors: list[dict] = []
    for result, faults in runs:
        errors += collect_errors(result, faults)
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
        for i in result.incidents:  # larger sample: every incident overlapping a fault
            ov = [
                (min(i.t_end, f.t_end) - max(i.t_start, f.t_start), f)
                for f in faults
                if min(i.t_end, f.t_end) > max(i.t_start, f.t_start)
            ]
            if ov:
                f = max(ov, key=lambda x: x[0])[1]
                ov_truth.append(truth_label(f))
                ov_pred.append(pred_label(i.kind, i.channel))
                ov_fam += i.family == f.family
                if f.family == SENSOR_FAMILY:
                    ov_ch_n += 1
                    ov_ch += i.channel == f.channel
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
    ov_f1, ov_per_kind = macro_f1(ov_truth, ov_pred)
    return {
        "n_runs": len(runs),
        "n_clean_runs": len(fp_clean),
        "n_faults": tp + fn,
        "errors": errors,
        "errors_by_type": dict(Counter(e["type"] for e in errors)),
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
        "classification_on_overlapping": {
            "n": len(ov_truth),
            "family_accuracy": ov_fam / len(ov_truth) if ov_truth else 0.0,
            "sensor_channel_accuracy": ov_ch / ov_ch_n if ov_ch_n else 0.0,
            "kind_macro_f1": ov_f1,
            "kind_f1": ov_per_kind,
        },
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def to_markdown(reps: dict[str, dict], coverage: dict | None) -> str:
    """`reps` maps method name -> evaluate() output; detection is shared (same windows)."""
    first = next(iter(reps.values()))
    d = first["detection"]
    n = first["classification_on_matched"]["n"]
    lines = [
        "# Benchmark",
        "",
        f"Source: synthetic. {first['n_runs']} held-out test runs ({first['n_clean_runs']} clean), "
        f"{first['n_faults']} injected faults. Generated by `make bench`; do not edit by hand.",
        "",
        "## Detection (event level, same windows for every method)",
        f"- Precision / recall at IoU >= {d['iou_min']}: "
        f"{_pct(d['precision'])} / {_pct(d['recall'])}",
        f"- Recall with any overlap: {_pct(d['recall_any_overlap'])}",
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
        *[f"| {k} | {v['n']} | {_pct(v['recall'])} |" for k, v in d["by_kind"].items()],
        "",
        f"## Classification ({n} matched incidents, identical for every method)",
        "",
        "| Method | Sensor vs physical | Sensor channel | Kind macro-F1 |",
        "|---|---|---|---|",
    ]
    for name, r in reps.items():
        c = r["classification_on_matched"]
        lines.append(
            f"| {name} | {_pct(c['family_accuracy'])} | {_pct(c['sensor_channel_accuracy'])} "
            f"| {c['kind_macro_f1']:.2f} |"
        )
    kinds = sorted({k for r in reps.values() for k in r["classification_on_matched"]["kind_f1"]})
    lines += [
        "",
        "Per-kind F1:",
        "",
        "| Kind | " + " | ".join(reps) + " |",
        "|---|" + "---|" * len(reps),
    ]
    for k in kinds:
        cells = [
            f"{r['classification_on_matched']['kind_f1'].get(k, 0.0):.2f}" for r in reps.values()
        ]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    n_ov = first["classification_on_overlapping"]["n"]
    lines += [
        "",
        f"### Same, on every incident that overlaps a fault ({n_ov} incidents)",
        "",
        "Larger sample: physical incidents mostly miss IoU 0.5, so the matched set above holds "
        "only a handful of them. Labels use the fault the incident overlaps most (as in training).",
        "",
        "| Method | Sensor vs physical | Sensor channel | Kind macro-F1 |",
        "|---|---|---|---|",
    ]
    for name, r in reps.items():
        c = r["classification_on_overlapping"]
        lines.append(
            f"| {name} | {_pct(c['family_accuracy'])} | {_pct(c['sensor_channel_accuracy'])} "
            f"| {c['kind_macro_f1']:.2f} |"
        )
    ov_kinds = sorted(
        {k for r in reps.values() for k in r["classification_on_overlapping"]["kind_f1"]}
    )
    lines += ["", "| Kind | " + " | ".join(reps) + " |", "|---|" + "---|" * len(reps)]
    for k in ov_kinds:
        cells = [
            f"{r['classification_on_overlapping']['kind_f1'].get(k, 0.0):.2f}"
            for r in reps.values()
        ]
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    for name, r in reps.items():
        conf = r["classification_on_matched"]["confusion"]
        cols = sorted({p for row in conf.values() for p in row})
        lines += [
            "",
            f"Confusion, {name} (rows: truth, columns: predicted). `pressure_drift` is the hard "
            "negative for `brake_fade`.",
            "",
            "| truth \\ pred | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for t, row in conf.items():
            lines.append(f"| {t} | " + " | ".join(str(row[p]) for p in cols) + " |")
    if coverage:
        lines += [
            "",
            f"## Expected-signal band (split conformal, target {_pct(coverage['target'])})",
            "",
            "Calibrated on held-out calibration runs, scored on healthy test samples (before the "
            "first injected fault). Samples within a run are autocorrelated, so the coverage is "
            "an observed number, not a guarantee; the worst single run is shown too.",
            "",
            "| Channel | Coverage | Worst run | Band width |",
            "|---|---|---|---|",
        ]
        for k, v in coverage["by_key"].items():
            lines.append(
                f"| {k} | {_pct(v['coverage'])} | {_pct(v['min_run_coverage'])} "
                f"| {v['band_width']:.3g} |"
            )
    return "\n".join(lines) + "\n"


app = typer.Typer(add_completion=False)


@app.command()
def main(
    data: Path = Path("data/generated/test"),
    out: Path = Path("site"),
    config: Path = Path("config/bike_sensors.yaml"),
    model: Path = Path("models/classifier.joblib"),
) -> None:
    cfg = load_config(config)
    bundle = load_model(model) if model.exists() else None
    loaded = []
    for p in sorted(data.glob("*.parquet")):
        df, meta = load_run(p)
        labels = json.loads(p.with_suffix(".labels.json").read_text())
        loaded.append((df, meta, [InjectedFault(**f) for f in labels["faults"]]))
    methods = {"rules": None, **({"gbt": bundle} if bundle else {})}
    reps = {
        name: evaluate([(engine.analyze(df, m, cfg, mdl), f) for df, m, f in loaded])
        for name, mdl in methods.items()
    }
    frames = {m.id: df for df, m, _ in loaded}
    for rep in reps.values():  # a small data slice per error, for the "what it got wrong" page
        for e in rep["errors"]:
            spans = [x for x in (e["incident"], e["fault"]) if x]
            e["window"] = window(
                frames[e["run_id"]],
                min(x["t_start"] for x in spans),
                max(x["t_end"] for x in spans),
            )
    cov = None
    if bundle and bundle.conformal:
        cov = uncertainty.coverage([(df, f) for df, _, f in loaded], bundle.conformal, cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps({"methods": reps, "coverage": cov}, indent=2))
    (out / "benchmark.md").write_text(to_markdown(reps, cov))
    typer.echo(f"wrote {out / 'benchmark.md'} and benchmark.json ({len(loaded)} runs)")


if __name__ == "__main__":
    app()
