"""Builds the whole Pages site: index, the run dossiers and the benchmark page."""

from __future__ import annotations

import json
from pathlib import Path

from telltale import engine, io
from telltale.report.render import (
    ERRORS_PAGE,
    dossier_html,
    errors_html,
    md_to_html,
    page_links,
    simple_page,
)

# config: "bike" (full channel set, GBT allowed) or "car" (wheel/GPS/IMU only, rules only)
RUNS = [
    {"name": "run04", "label": "Run 04 (dropout)", "config": "bike"},
    {"name": "run09", "label": "Run 09 (fade)", "config": "bike"},
    {"name": "run_comma", "label": "Real car (injected faults)", "config": "car"},
]


def _summary(result) -> str:
    if not result.incidents:
        return "Nothing flagged."
    return "; ".join(
        f"{'sensor fault' if i.family == 'sensor' else 'physical shift'}: "
        f"{i.kind.replace('_', ' ')} ({i.channel})"
        for i in result.incidents
    )


def _benchmark_errors(bench_md: Path | None) -> tuple[list[dict], dict] | None:
    """Errors of the shipped method (GBT, else rules) from benchmark.json next to benchmark.md."""
    path = bench_md.with_suffix(".json") if bench_md else None
    if not path or not path.exists():
        return None
    methods = json.loads(path.read_text())["methods"]
    rep = methods.get("gbt") or methods["rules"]
    if not rep.get("errors") or not all("window" in e for e in rep["errors"]):
        return None
    return rep["errors"], rep["errors_by_type"]


def build_site(
    samples: Path,
    out: Path,
    config: Path,
    car_config: Path | None,
    model: Path | None,
    bench_md: Path | None,
    app_data: Path | None = None,
) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    cfgs = {"bike": io.load_config(config)}
    if car_config:
        cfgs["car"] = io.load_config(car_config)
    bundle = io.load_model(model) if model and model.exists() else None
    has_bench = bool(bench_md and bench_md.exists())
    todo = [r for r in RUNS if r["config"] in cfgs and (samples / f"{r['name']}.parquet").exists()]
    errors = _benchmark_errors(bench_md)
    pages = page_links(todo, has_bench, bool(errors))
    written, runs = [], []
    for r in todo:
        name = r["name"]
        df, meta = io.load_run(samples / f"{name}.parquet")
        cfg = cfgs[r["config"]]
        # The GBT and its band are trained on the bike channel set; the car uses the rules.
        result = engine.analyze(df, meta, cfg, bundle if r["config"] == "bike" else None)
        if app_data:
            io.save_result(df, result, app_data)
        (out / f"{name}.html").write_text(dossier_html(df, result, pages), encoding="utf-8")
        written.append(out / f"{name}.html")
        fam = result.incidents[0].family if result.incidents else "none"
        runs.append(
            {
                "href": f"{name}.html",
                "title": meta.title,
                "source": meta.source,
                "summary": _summary(result),
                "family": fam,
                "families": sorted({i.family for i in result.incidents}),
            }
        )
    if has_bench:
        body = md_to_html(bench_md.read_text())
        (out / "benchmark.html").write_text(
            simple_page("page.html.j2", title="Benchmark", content=body, pages=pages),
            encoding="utf-8",
        )
        written.append(out / "benchmark.html")
    if errors:
        errs, by_type = errors
        (out / ERRORS_PAGE).write_text(errors_html(errs, by_type, pages), encoding="utf-8")
        written.append(out / ERRORS_PAGE)
    (out / "index.html").write_text(
        simple_page(
            "index.html.j2",
            runs=runs,
            has_bench=has_bench,
            errors_page=ERRORS_PAGE if errors else None,
            pages=[],
        ),
        encoding="utf-8",
    )
    written.append(out / "index.html")
    return written
