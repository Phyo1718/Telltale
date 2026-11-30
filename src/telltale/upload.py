"""Analyse a user-supplied run: rules only, in memory. Nothing is written, logged or kept.

Pure on purpose (bytes in, result out) so the Streamlit page stays thin and tests need no UI.
Imports no sklearn/shap: `engine` loads the GBT type only for type hints.
"""

from __future__ import annotations

import io as _io
from pathlib import Path

import numpy as np
import pandas as pd

from telltale import engine, io, residuals
from telltale.schema import AnalysisResult, RunMeta

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
LAYOUTS = {
    "bike": (
        "Bike: 6 channels (wheel speeds, GPS, IMU, brake pressure, disc temperature)",
        "bike_sensors.yaml",
    ),
    "car": ("Car: 4 channels (wheel speeds, GPS, IMU)", "car_comma.yaml"),
}
MAX_BYTES = 5_000_000
MAX_ROWS = 60_000  # 20 minutes at 50 Hz: keeps the in-memory run to a few seconds
MIN_ROWS = 250  # 5 s at 50 Hz: shorter than the detectors' own windows
RATE_TOLERANCE = 0.2


class UploadError(ValueError):
    """A problem the visitor can fix. The message is shown as is."""


def required_columns(config: dict) -> list[str]:
    return ["t", *residuals.channels(config)]


def read_table(name: str, data: bytes) -> pd.DataFrame:
    if len(data) > MAX_BYTES:
        raise UploadError(
            f"File is {len(data) / 1e6:.1f} MB; the limit is {MAX_BYTES / 1e6:.0f} MB."
        )
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".csv":
            return pd.read_csv(_io.BytesIO(data))
        if suffix in (".parquet", ".pq"):
            return pd.read_parquet(_io.BytesIO(data))
    except Exception as exc:  # parsers raise many types; the visitor needs one readable line
        raise UploadError(f"Could not read {name} as {suffix[1:]}: {type(exc).__name__}.") from exc
    raise UploadError("Use a .csv or .parquet file.")


def check(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Return only the needed columns as floats, or raise UploadError saying what to fix."""
    need = required_columns(config)
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise UploadError(
            f"Missing column(s): {', '.join(missing)}. Expected: {', '.join(need)} "
            "(t in seconds, speeds in m/s, a_imu in m/s²)."
        )
    try:
        out = df[need].astype(float).reset_index(drop=True)
    except (TypeError, ValueError) as exc:
        raise UploadError("Every needed column must be numeric.") from exc
    if len(out) < MIN_ROWS:
        raise UploadError(f"Only {len(out)} rows; need at least {MIN_ROWS} (5 s at 50 Hz).")
    if len(out) > MAX_ROWS:
        raise UploadError(f"{len(out)} rows; the limit is {MAX_ROWS} (20 min at 50 Hz).")
    if not np.isfinite(out.to_numpy()).all():
        bad = [c for c in need if not np.isfinite(out[c]).all()]
        raise UploadError(f"Empty or non-finite values in: {', '.join(bad)}.")
    dt = np.diff(out["t"].to_numpy())
    if (dt <= 0).any():
        raise UploadError("Column t must be strictly increasing (seconds).")
    want = 1.0 / config["sample_rate_hz"]
    if abs(float(np.median(dt)) - want) > RATE_TOLERANCE * want:
        raise UploadError(
            f"Sample step is {np.median(dt) * 1000:.0f} ms; the engine expects "
            f"{want * 1000:.0f} ms ({config['sample_rate_hz']} Hz). Resample first."
        )
    return out


def analyze_upload(
    name: str, data: bytes, layout: str, config_dir: Path = CONFIG_DIR
) -> tuple[pd.DataFrame, AnalysisResult]:
    if layout not in LAYOUTS:
        raise UploadError(f"Unknown layout: {layout}.")
    config = io.load_config(config_dir / LAYOUTS[layout][1])
    df = check(read_table(name, data), config)
    meta = RunMeta(id="uploaded", title=f"Your file: {Path(name).name}", source="uploaded")
    return df, engine.analyze(df, meta, config, None)
