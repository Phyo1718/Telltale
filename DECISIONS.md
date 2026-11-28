# DECISIONS — Telltale

Status: **proposed** (awaiting approval). ⚠ = hard to change later.

| Area | Options (trade-off) | Pick + why |
|---|---|---|
| Language | Python only · Python + TS frontend (2 stacks) | **Python 3.11+ only.** One language for sim, ML, report and app. |
| Packaging | requirements.txt only · pyproject + requirements.txt | **pyproject.toml** (gives the `telltale` CLI entry point) **+ pinned requirements.txt** for `.venv`. PyPI dist name `telltale-telemetry` (`telltale` is taken); import name stays `telltale`. |
| CLI | argparse (stdlib, plain) · Typer (+Rich, nicer `--help` and summary table) | **Typer.** The terminal summary goes in the README GIF, so it should look good. |
| Data frames | pandas · polars | **pandas + pyarrow.** sklearn, SHAP, Plotly and Streamlit all expect pandas. Data is small (minutes at 50–100 Hz). |
| ⚠ Storage | SQLite · files | **Files only**: Parquet/CSV runs, YAML config, JSON results. The brief says no DB. |
| ⚠ Result contract | ad-hoc dicts · pydantic · dataclasses → JSON | **Stdlib dataclasses serialised to JSON** (`schema.py`). The CLI, report, app and benchmark all read this one contract, so it's the real "schema" to get right. No pydantic dependency. |
| Simulator | 1-D longitudinal · 2-D with lean/cornering | **1-D longitudinal** with drag, rolling resistance, brake gain, a disc-temperature model (fade), wheel slip and sensor noise. Seeded, with labelled fault injection. |
| Detection | raw-value thresholds · ML anomaly detector · **cross-check residuals** | **Residuals** between redundant estimates (front/rear/GPS/∫IMU speed, pressure→decel), scored with a rolling robust z-score (median/MAD) and merged into windows. A **regime tracker** fits a rolling brake gain (decel per bar) and runs CUSUM on it to catch physical shifts. |
| Classifier | rules only · GBT · deep learning | **Rule baseline + sklearn GradientBoosting** on residual features. Two levels: sensor vs physical, then fault type. No libomp hassle on macOS, unlike LightGBM/XGBoost. SHAP TreeExplainer supports it. |
| Explainability | SHAP · permutation importance | **SHAP**, computed offline. Per-incident values are stored in the result JSON, so the app never imports shap. |
| Uncertainty | ±2σ · MAPIE · hand-rolled split conformal | **Hand-rolled split conformal** (~40 lines, easy to defend). Calibrated on held-out *runs*, because whole runs are the exchangeable unit, not timesteps. Report empirical coverage on test runs. |
| Expected signal | — | Bike: rebuilt from the redundant channels, with a conformal band. Real car data: the same engine with a different sensor config (4 wheel speeds + GPS + IMU). |
| ⚠ Charts | Plotly (WebGL, best zoom/pan, ~4 MB inline JS) · Vega-Lite/Altair (~0.8 MB, slower on long series) | **Plotly**, one `charts.py` shared by the report and Streamlit (`st.plotly_chart`). Series are decimated with min-max to ≤5k points per trace. Report size gets measured in M1; a custom partial bundle is the fallback if a phone load is too slow. |
| Report | Jinja2 + inline assets · Quarto · Dash export | **Jinja2 template, single file**, plotly.js inlined (`include_plotlyjs=True`), no CDN. |
| Real data | SKAB / CWRU / IMS (no redundancy) · comma2k19 | **comma2k19 sample (MIT)**: a one-off script extracts 1–2 min of wheel speeds, GPS and IMU to `data/samples/` (<5 MB, committed). Labelled sensor faults are injected into the real signals. It's labelled "real signals, injected faults". |
| App | Streamlit Cloud · HF Spaces · Dash on Render | **Streamlit Community Cloud**, one screen, reads precomputed JSON/Parquet. Has its own light `app/requirements.txt` (no shap or sklearn). |
| ⚠ Hosting | GitHub Pages · Netlify | **GitHub Pages** via Actions, for the dossier and benchmark pages. Free and close to the code. |
| CI | GitHub Actions | ruff → pytest → train (seeded) → benchmark → build reports → deploy Pages. Benchmark numbers come only from CI or `make bench`, never hand-written. |
| Testing | pytest | Unit (sim physics, fault injectors, residuals, conformal coverage), determinism (same seed → identical result JSON), end-to-end golden test of `telltale analyze`. |
| Auth / payments | — | None. Public, no personal data, no GDPR scope. |
| Model artefact | train on every run · commit small artefact | **Commit `models/*.joblib` (<1 MB) + `conformal.json`** so clone → one command works. sklearn version pinned; CI retrains and checks for drift. |

## Evaluation protocol (fixed before modelling)
- Split train / calibration / test **by seed (whole runs)**, never by window, to avoid leakage.
- Detection: event-level precision/recall (≥50% IoU overlap with an injected interval) and detection delay.
- Classification: sensor-vs-physical accuracy plus fault-type macro-F1, GBT vs rule baseline.
- Uncertainty: empirical coverage of the 90% band on test runs, and mean band width.
- Hard negative included on purpose: **brake-pressure sensor drift vs real brake fade** (both reduce decel per bar). Disc temperature and the other channels staying consistent are what separate them.

## Spike: comma2k19 sample (M2, 2026-11-28) — **GO**
- Source: the Hugging Face mirror `commaai/comma2k19` (MIT) has a `data/demo-*.parquet` split (3 files, ~75–80 MB each, 64 segments in total) with the processed logs. No need to pull the 9 GB `raw_data/Chunk_*.zip` files.
- Checked one segment (`b0c9d2329ad1606b|2018-07-27--06-03-57/10`, 60 s): 4 wheel speeds at ~83 Hz (`CAN__wheel_speed`, shape N×4, no NaNs), CAN speed (~83 Hz), accelerometer 110 Hz (N×3), u-blox GNSS 5 Hz (N×6). So the channels `car_comma.yaml` needs are all there, at different rates, so M7 must resample to one grid.
- Caveats for M7: (1) that segment is steady highway cruise (30–33 m/s) with no hard braking, so pick a segment with braking and a stop; (2) a car has no brake-pressure or disc-temperature channels, so only the wheel/GPS/IMU cross-checks apply (as already stated above); (3) the GNSS column meaning (speed index) is not yet confirmed; (4) the raw download is ~80 MB and is not committed. `extract_comma_sample.py` downloads one demo file, writes ≤5 MB to `data/samples/`.
- Not done in M2: no extraction script yet (M7).

## M3 decisions (2026-11-28)
- **Slip guard by physics, not by baseline split.** Smoothed wheel-speed residuals fire on hard braking (rear slips more than front). The expected slip, `coeff·(decel/g)²·v` with the coefficients from config, is subtracted, so the clean-run false-positive gate holds.
- **Noise level = quantile of |2nd difference|, not std.** A brake edge disturbs a few samples of a 1 s window, noise disturbs all of them; the std version gave ~270 false incidents on 40 runs.
- **IMU disagreement outranks pressure-at-rest.** A dead IMU makes the bike look not braking, which fakes a pressure alarm. Pressure drift never trips the IMU cross-check, so the ordering is safe.
- **Regime baseline is fixed, not per run.** Healthy gain ratio 0.92 (measured on train clean runs, range 0.87-1.0), sigma 0.05 in log. A per-run median is pulled down when several events are already degraded (fade flagged 43% → 81% of the time with an event in the window). It must be recalibrated if the simulator's brake model changes.
- **Shift windows are widened across unobserved gaps**, to the midpoint between the last healthy and first flagged brake event, capped at 1.5 s per side (calibrated on train: plateau at 1.5-2.0 s). Gain can only be measured while braking.
- **Load change vs weak brakes** is told apart by re-acceleration: mass ratio = nominal peak accel `(F_drive_max/m − c_rr·g)` over observed peak accel after the event. Healthy runs read 1.0, +50% mass reads ~1.5, threshold 1.2. Invisible if the window ends before the bike re-accelerates.
- **IoU protocol kept (≥0.5)** even though physical faults lose at it: a hot disc stays faded after the labelled window, and braking is only observable in events. Any-overlap recall is reported next to it, not instead of it.
- **Pressure drift scoring:** any drift on `p_brake` is scored as `pressure_drift` (the fade hard negative); the engine cannot, and should not, tell the two injections apart.
- **Rule baseline reports `confidence: null`.** A calibrated confidence only comes with the GBT and conformal step (M4).
