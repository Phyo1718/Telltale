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

## M4 decisions (2026-11-28)
- **One binary GBT per label, not a multi-class GBT.** SHAP's TreeExplainer supports `GradientBoostingClassifier` only for binary targets (found in the smoke test). Family is one binary model; kind is one-vs-rest within the predicted family, SHAP explains the winning label's model. Kind scores are renormalised over the family's labels and multiplied by P(family): a model score, not a calibrated confidence, and labelled that way.
- **The GBT replaces the verdict, not the detector.** Windows and the sensor channel still come from the cross-checks. The GBT only decides family and kind (`pressure_drift` maps to a drift on `p_brake`). So detection numbers are identical for both methods and only classification is compared.
- **Training data is generated, not just the 100-run train split.** 100 runs gave ~410 labelled incidents and only ~20-35 per physical kind. Grouped CV on training rows (by seed) went from 0.88 to 0.95 macro-F1 with 1000 extra simulator seeds (one-off check, not a make target). The extra seeds (1000-1999) sit outside every split, and `train.py` asserts they cannot overlap calibration or test seeds. Hyperparameters were left at the default: a bigger model did not help in the same CV.
- **Labels for training and the second eval view use max overlap, not IoU>=0.5.** Physical incidents mostly miss IoU 0.5 but are still classified at run time, so the IoU-matched set has only a handful of them. Both views are printed; the IoU protocol is unchanged.
- **Honest result: the GBT does not clearly beat the rules.** Both are 100% on sensor-vs-physical and within noise on kind macro-F1 (65 overlapping test incidents). The GBT helps on kinds where the rules lacked a signature (load change, spike) and loses on a few others. I report the tie rather than pick the view where it wins.
- **Expected signal is rebuilt from the other channels only.** A speed from the other two speed sources (including the slip model, computed without the channel itself: a test caught a leak through the shared speed reference), the IMU from the wheel-speed slope, pressure from decel at healthy gain, disc temperature from the disc model, and for physical incidents the decel the brakes should give for the measured pressure. That last one is defined only while braking, because the drive force is unknown to the model.
- **Conformal on healthy samples only.** Calibration and coverage use clean runs plus the part of faulted runs before the first fault minus 2 s. Anything after a fault is excluded because a hot disc and other physical effects outlive the label. The band is a constant half-width per channel: simple and defensible, wide on noisy channels. Coverage is reported on test runs (mean over runs plus the worst run), since samples within a run are autocorrelated and the guarantee is exchangeability across runs, not samples.
- **CI retrains and checks drift on the conformal quantiles, not on the joblib bytes.** Pickled sklearn models differ across versions and platforms, the quantiles do not (tolerance 2%). The committed model is what ships; the drift check only fails when retraining no longer reproduces the calibration.
- **shap is imported lazily** inside prediction, so rule-only runs and the future app never import it.

## M7a decisions (2026-11-29)
- **Real data = sensor faults only, rules only.** A car has no brake-pressure or disc-temperature channel, so there is no regime tracker and no physical fault. The GBT and the conformal band are tied to the simulated bike's noise and feature set, so `engine.analyze` refuses a model for any config whose `channels` differ from the bike (and the CLI/site fall back to rules). Config key `channels` defaults to the bike list, so bike output is byte-identical (golden, determinism and sample-file checks).
- **Spike resolved.** GNSS column 2 of `live_gnss_ublox` is speed (its mean matches the wheel speeds on three segments); lat/lon are constant, so the data is anonymised. Wheel order is taken as FL, FR, RL, RR from the dataset docs: `v_front`/`v_rear` are axle means, so only the pairing matters to the cross-checks.
- **Resampling to 50 Hz:** 88 Hz wheel and 110 Hz IMU are bin-averaged (anti-alias), the 5 Hz GNSS is a zero-order hold (like the bike's 10 Hz GPS).
- **GNSS lag compensated by one fixed constant, 0.28 s.** The u-blox speed lags the wheels: median over the 11 demo segments with enough speed change to measure it (range 0.12-0.62 s). Without it the front-vs-GPS residual had a heavy tail during every speed change (13.9 z on a clean run).
- **IMU axis picked, not assumed:** the axis whose smoothed signal best follows d(speed)/dt (always axis 0 on dynamic segments, corr 0.76-0.99), sign fixed so positive = acceleration, mounting-tilt/gravity bias removed by regression. Fitted slope ~1.0 means the scale already matches.
- **Sigma floors calibrated on other segments, not the showcase.** Per detector: 90th percentile over the 21 demo segments other than the showcase of each segment's largest deviation, divided by 5; the floor is `max(measured, bike value)` so the car is never more sensitive than the bike. Showcase = `2018-07-29--16-37-17/4` (stop-and-go, moving throughout; chosen for having accelerate/brake cycles, which is a selection, so it is disclosed here). It raises 0 false incidents. Calibration segments are not independent test data: 4 of 21 raise at least one incident (3 isolated spikes, 1 short drift on GPS), so ~80% clean by construction near the 90% target. Some may be genuine sensor glitches in the real log, which is not checked.
- **Injected faults are blatant relative to real noise** (dropout, 8 s GPS drift at 0.4 m/s per s, 6 s frozen rear wheel), all detected and classified correctly. This says nothing about subtle faults; a detection-limit sweep is in IDEAS.md.
- **No braking-slip model for the car** (`slip: 0`), not measured. No brake-force residuals use it.
- **Download is manual and not in CI:** `scripts/extract_comma_sample.py --download` fetches one ~80 MB HF file into gitignored `data/raw/`; only the 0.08 MB clean segment is committed. `make data` then injects the faults (`run_comma`).
