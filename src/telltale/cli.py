from __future__ import annotations

import webbrowser
from pathlib import Path

import typer

from telltale import engine, io
from telltale.report.render import render_report

app = typer.Typer(add_completion=False, help="Sensor fault vs physical regime shift forensics.")

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "bike_sensors.yaml"


@app.callback()
def main() -> None:
    """Telltale CLI."""


@app.command()
def analyze(
    run: Path,
    config: Path = DEFAULT_CONFIG,
    out: Path = Path("report.html"),
    open_browser: bool = typer.Option(True, "--open/--no-open"),
) -> None:
    """Analyze a run, print a summary and write a single-file HTML report."""
    df, meta = io.load_run(run)
    result = engine.analyze(df, meta, io.load_config(config))
    typer.echo(f"{meta.title} [{meta.source}]: {len(result.incidents)} incident(s)")
    for i in result.incidents:
        typer.echo(f"  #{i.id} {i.family}/{i.kind} on {i.channel}  {i.t_start:.2f}-{i.t_end:.2f} s")
    path = render_report(df, result, out)
    typer.echo(f"report: {path}")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    app()
