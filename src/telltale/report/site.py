"""Builds the whole Pages site: index, two dossiers and the benchmark page."""

from __future__ import annotations

from pathlib import Path

from telltale import engine, io
from telltale.report.render import dossier_html, md_to_html, page_links, simple_page

RUNS = ["run04", "run09"]


def _summary(result) -> str:
    if not result.incidents:
        return "Nothing flagged."
    return "; ".join(
        f"{'sensor fault' if i.family == 'sensor' else 'physical shift'}: "
        f"{i.kind.replace('_', ' ')} ({i.channel})"
        for i in result.incidents
    )


def build_site(
    samples: Path,
    out: Path,
    config: Path,
    model: Path | None,
    bench_md: Path | None,
    app_data: Path | None = None,
) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    cfg = io.load_config(config)
    bundle = io.load_model(model) if model and model.exists() else None
    has_bench = bool(bench_md and bench_md.exists())
    pages = page_links(has_bench)
    written, runs = [], []
    for name in RUNS:
        df, meta = io.load_run(samples / f"{name}.parquet")
        result = engine.analyze(df, meta, cfg, bundle)
        if app_data:
            io.save_result(df, result, app_data)
        (out / f"{name}.html").write_text(dossier_html(df, result, pages), encoding="utf-8")
        written.append(out / f"{name}.html")
        fam = result.incidents[0].family if result.incidents else "none"
        runs.append(
            {
                "href": f"{name}.html",
                "title": meta.title,
                "summary": _summary(result),
                "family": fam,
            }
        )
    if has_bench:
        body = md_to_html(bench_md.read_text())
        (out / "benchmark.html").write_text(
            simple_page("page.html.j2", title="Benchmark", content=body, pages=pages),
            encoding="utf-8",
        )
        written.append(out / "benchmark.html")
    (out / "index.html").write_text(
        simple_page("index.html.j2", runs=runs, has_bench=has_bench, pages=[]), encoding="utf-8"
    )
    written.append(out / "index.html")
    return written
