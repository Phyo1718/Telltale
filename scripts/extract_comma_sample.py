"""One-off: cut one comma2k19 segment into a 50 Hz run with the car channel layout.

Not part of CI. Source: Hugging Face mirror commaai/comma2k19 (MIT), `data/demo-*.parquet`.
    python scripts/extract_comma_sample.py --segment "b0c9d2329ad1606b|2018-07-29--16-37-17/4"
Writes data/samples/comma_clean.parquet (+ .labels.json, source=real, no faults).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import typer

from telltale.io import save_run
from telltale.schema import RunMeta

URL = "https://huggingface.co/datasets/commaai/comma2k19/resolve/main/data/{name}"
P = "processed_log__"
FIELDS = [
    f"log.{P}{k}"
    for k in (
        "CAN__wheel_speed__t",
        "CAN__wheel_speed__value",
        "IMU__accelerometer__t",
        "IMU__accelerometer__value",
        "GNSS__live_gnss_ublox__t",
        "GNSS__live_gnss_ublox__value",
    )
]
FS_HZ = 50
# u-blox speed lags the wheel speed: median 0.28 s over the 11 segments of the demo file with
# enough speed change to measure it (range 0.12-0.62 s). A fixed shift, applied to every run.
GNSS_LAG_S = 0.28
GNSS_SPEED_COL = 2  # checked: its mean matches the wheel speeds on three segments


def _bin_mean(t: np.ndarray, v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Mean of the samples falling in each grid cell (anti-aliases the 88/110 Hz sources)."""
    idx = np.floor((t - grid[0]) * FS_HZ + 0.5).astype(int)
    ok = (idx >= 0) & (idx < len(grid))
    out = np.full((len(grid), v.shape[1]), np.nan)
    for j in range(v.shape[1]):
        s = np.bincount(idx[ok], weights=v[ok, j], minlength=len(grid))
        n = np.bincount(idx[ok], minlength=len(grid))
        out[:, j] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return pd.DataFrame(out).interpolate(limit_direction="both").to_numpy()


def _hold(t: np.ndarray, v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Zero-order hold: a 5 Hz GNSS fix is valid until the next one arrives."""
    return v[np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)]


def build_run(log: dict) -> tuple[pd.DataFrame, dict]:
    """Channels: v_front/v_rear = axle means (wheel order FL, FR, RL, RR as documented by the
    dataset), v_gps = u-blox speed, a_imu = longitudinal accelerometer axis, picked as the axis that
    best follows d(speed)/dt, de-biased (gravity + mounting tilt)."""
    wt, wv = (
        np.asarray(log[f"{P}CAN__wheel_speed__t"]),
        np.asarray(log[f"{P}CAN__wheel_speed__value"]),
    )
    it, iv = (
        np.asarray(log[f"{P}IMU__accelerometer__t"]),
        np.asarray(log[f"{P}IMU__accelerometer__value"]),
    )
    gt, gv = (
        np.asarray(log[f"{P}GNSS__live_gnss_ublox__t"]),
        np.asarray(log[f"{P}GNSS__live_gnss_ublox__value"]),
    )
    t0, t1 = max(wt[0], it[0], gt[0]), min(wt[-1], it[-1], gt[-1])
    grid = t0 + np.arange(int((t1 - t0) * FS_HZ)) / FS_HZ
    w = _bin_mean(wt, wv, grid)
    imu = _bin_mean(it, iv, grid)
    v_front, v_rear = w[:, :2].mean(1), w[:, 2:].mean(1)
    v_gps = _hold(gt - GNSS_LAG_S, gv[:, GNSS_SPEED_COL], grid)

    dv = np.gradient(
        pd.Series((v_front + v_rear) / 2).rolling(25, center=True, min_periods=1).mean(), 1 / FS_HZ
    )
    sm = pd.DataFrame(imu).rolling(25, center=True, min_periods=1).mean().to_numpy()
    corr = [np.corrcoef(sm[:, j], dv)[0, 1] for j in range(3)]
    ax = int(np.argmax(np.abs(corr)))
    sign = 1.0 if corr[ax] > 0 else -1.0
    slope, bias = np.polyfit(dv, sign * sm[:, ax], 1)
    a_imu = sign * imu[:, ax] - bias  # keep the measured scale; `slope` is reported, not forced
    df = pd.DataFrame(
        {
            "t": np.arange(len(grid)) / FS_HZ,
            "v_front": v_front,
            "v_rear": v_rear,
            "v_gps": v_gps,
            "a_imu": a_imu,
        }
    )
    info = {
        "axis": ax,
        "sign": sign,
        "corr": [round(float(c), 3) for c in corr],
        "slope": round(float(slope), 3),
        "bias_mps2": round(float(bias), 3),
    }
    return df.astype("float64"), info


def _read_segment(raw: Path, segment: str) -> dict:
    f = pq.ParquetFile(raw)
    for rg in range(f.metadata.num_row_groups):
        for r in f.read_row_group(rg, columns=["segment_id", *FIELDS]).to_pylist():
            if r["segment_id"] == segment:
                return r["log"]
    raise SystemExit(f"segment {segment!r} not in {raw}")


app = typer.Typer(add_completion=False)


@app.command()
def main(
    segment: str = "b0c9d2329ad1606b|2018-07-29--16-37-17/4",
    raw_name: str = "demo-00000-of-00003.parquet",
    raw_dir: Path = Path("data/raw"),
    out: Path = Path("data/samples/comma_clean.parquet"),
    download: bool = typer.Option(False, help="Fetch the ~80 MB demo file if it is missing."),
) -> None:
    raw = raw_dir / raw_name
    if not raw.exists():
        if not download:
            raise SystemExit(f"{raw} missing; pass --download (about 80 MB)")
        raw_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(name=raw_name), raw)
    df, info = build_run(_read_segment(raw, segment))
    meta = RunMeta(
        id="comma_clean", title=f"comma2k19 {segment.split('|')[1]} (real, clean)", source="real"
    )
    save_run(df, meta, [], out)
    typer.echo(
        f"{len(df)} rows @ {FS_HZ} Hz -> {out} ({out.stat().st_size / 1e6:.2f} MB); imu {info}"
    )


if __name__ == "__main__":
    app()
