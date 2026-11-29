from __future__ import annotations

import webbrowser
from pathlib import Path

import typer

from telltale import engine, io, residuals
from telltale.report.render import render_report
from telltale.report.site import build_site

app = typer.Typer(add_completion=False, help="Sensor fault vs physical regime shift forensics.")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "bike_sensors.yaml"
DEFAULT_MODEL = ROOT / "models" / "classifier.joblib"


@app.callback()
def main() -> None:
    """Telltale CLI."""


@app.command()
def analyze(
    run: Path,
    config: Path = DEFAULT_CONFIG,
    out: Path = Path("report.html"),
    model: Path = DEFAULT_MODEL,
    rules_only: bool = typer.Option(False, "--rules-only", help="Skip the GBT, use the rules."),
    open_browser: bool = typer.Option(True, "--open/--no-open"),
) -> None:
    """Analyze a run, print a summary and write a single-file HTML report."""
    df, meta = io.load_run(run)
    cfg = io.load_config(config)
    # The GBT and its band are tied to the bike channel set; other layouts use the rules.
    bike = set(residuals.channels(cfg)) == set(residuals.CHANNELS)
    bundle = None if rules_only or not bike or not model.exists() else io.load_model(model)
    result = engine.analyze(df, meta, cfg, bundle)
    method = "gbt" if bundle else "rules"
    typer.echo(f"{meta.title} [{meta.source}, {method}]: {len(result.incidents)} incident(s)")
    for i in result.incidents:
        conf = f"  score {i.confidence:.2f}" if i.confidence is not None else ""
        typer.echo(
            f"  #{i.id} {i.family}/{i.kind} on {i.channel}  {i.t_start:.2f}-{i.t_end:.2f} s{conf}"
        )
        if i.shap:
            top = ", ".join(f"{k} {v:+.2f}" for k, v in list(i.shap.items())[:3])
            typer.echo(f"      why: {top}")
    path = render_report(df, result, out)
    typer.echo(f"report: {path}")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())


@app.command()
def site(
    samples: Path = Path("data/samples"),
    out: Path = Path("site"),
    config: Path = DEFAULT_CONFIG,
    car_config: Path = ROOT / "config" / "car_comma.yaml",
    model: Path = DEFAULT_MODEL,
    bench: Path = Path("site/benchmark.md"),
    app_data: Path = Path("app/data"),
) -> None:
    """Build the Pages site and the precomputed result files the Streamlit app reads."""
    for p in build_site(samples, out, config, car_config, model, bench, app_data):
        typer.echo(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    app()
