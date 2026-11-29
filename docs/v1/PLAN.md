# PLAN — Telltale

Status: **v1 complete** (M1-M7 done). Original brief: `docs/brief.md`. Method rationale: `DECISIONS.md`.

## Goal
For each flagged window in multi-channel vehicle telemetry, say whether **the sensor is lying or the physics is changing**, explain why, and show what the signal should have read. Ship it as a CLI, a single-file HTML dossier (GitHub Pages) and a one-screen Streamlit inspector, with a CI-generated benchmark.

## Non-goals (v1)
PDF export, databases, deep learning, multi-page dashboards, lean/cornering dynamics, live streaming input, user accounts.

## MVP = M1–M5 (CLI + dossier + benchmark on synthetic runs, deployed). M6–M7 = full v1.

## Design

**Architecture.** A single pure function, `telltale.engine.analyze(run, config, model) -> AnalysisResult`, is the only analysis path. Inputs (simulator output, CSV/Parquet, comma sample) are normalised to one channel layout described by a sensor YAML. The engine computes cross-check residuals, detects windows, tracks physical parameters, classifies, attaches SHAP and conformal bands, and returns a JSON-serialisable result. The CLI, the report renderer, the Streamlit app and the benchmark are thin consumers of that result. `charts.py` builds the Plotly figures used by both the report and the app.

```mermaid
flowchart LR
  SIM[sim: bike model + fault injection] --> RUN[(run.parquet + labels.json)]
  REAL[comma2k19 sample + injected faults] --> RUN
  CFG[config/*.yaml] --> ENG
  RUN --> ENG[engine.analyze]
  MODEL[(models/*.joblib + conformal.json)] --> ENG
  ENG --> RES[(result.json)]
  RES --> CLI[CLI summary]
  RES --> REP[report.html via Jinja2 + charts.py]
  RES --> APP[Streamlit Inspector via charts.py]
  RES --> BENCH[benchmark.md/json]
  REP --> PAGES[GitHub Pages]
```

```
telltale/
├── pyproject.toml  requirements.txt  requirements-dev.txt  Makefile
├── config/            bike_sensors.yaml  car_comma.yaml
├── src/telltale/
│   ├── cli.py  engine.py  schema.py  io.py  charts.py
│   ├── sim/           vehicle.py  faults.py  scenarios.py
│   ├── residuals.py   detect.py  regime.py
│   ├── classify/      features.py  rules.py  model.py
│   ├── uncertainty.py explain.py  benchmark.py
│   └── report/        render.py  templates/dossier.html.j2
├── app/               streamlit_app.py  requirements.txt
├── scripts/           generate_dataset.py  train.py  extract_comma_sample.py
├── models/            classifier.joblib  conformal.json        (committed, small)
├── data/samples/      comma_sample.parquet  run04.parquet ...  (committed, <5 MB each)
├── data/generated/    (gitignored)      site/  (gitignored build output)
├── tests/
└── .github/workflows/ci.yml
```

**Data model** (dataclasses in `schema.py`, serialised to JSON):
- `Run`: DataFrame `t, v_front, v_rear, v_gps, a_imu, p_brake, T_disc?` plus `RunMeta{id, title, source: synthetic|real, seed, config}`.
- `InjectedFault` (ground truth): `{kind, family: sensor|physical, channel, t_start, t_end, params}`.
- `Incident`: `{id, t_start, t_end, channel, family, kind, confidence, rule_violated, shap: {feature: value}, expected: {t[], mean[], lo[], hi[]}}`.
- `AnalysisResult`: `{meta, incidents[], residual_summary, regime_trace, version}`.
- `BenchmarkReport`: `{detection P/R/delay, family_acc, kind_macroF1 (GBT vs rules), coverage@90, band_width, n_runs, seeds}`.

**Key risks and early tests**
| Risk | Early test |
|---|---|
| Wheel slip under hard braking triggers false sensor faults | M3: false-positive rate on 50 clean runs must be ≤1 incident/run before moving on |
| Pressure-sensor drift looks like brake fade | M2 includes it as a hard negative. M3/M4 report its confusion row explicitly |
| comma2k19 sample is hard to get or has unusable channels | Spike at the end of M2 (≤1 h): get one segment and check channels and rates. Fallback: "no real data in v1", stated in the README |
| Inline Plotly makes the report too heavy on a phone | M1: measure file size and phone load. Fallback: partial plotly.js bundle |
| SHAP/sklearn install or compatibility on M2 Mac | M4 starts with a 10-line SHAP smoke test |
| Conformal exchangeability for time series | Calibrate on held-out runs and report empirical coverage honestly |
| Streamlit Cloud cold start | README leads with the static dossier; the inspector is secondary |

## Milestones (one session each)

**M1 Walking skeleton. ✅ done** Minimal simulator (constant-decel stop) + dropout injector → one residual (`v_front − v_rear`) → threshold detection → `telltale analyze run.parquet` prints one incident and writes `report.html` with one Plotly chart and a shaded interval → CI runs ruff + pytest and deploys the report to Pages.
*Done when:* the Pages URL shows the report; `make test` is green; report size is recorded in the README.
*Notes:* Global (not rolling) median/MAD z-score, because a rolling baseline absorbs a sustained dropout. CI uses Python 3.12 (numpy 2.5.5 needs it); `requirements.txt` uses `>=` lower bounds. Live at https://phyo1718.github.io/Telltale/ (4.85 MB).

**M2 Simulator and fault library. ✅ done** 1-D bike model (drag, rolling resistance, brake gain, disc temperature, slip, noise), `bike_sensors.yaml`, injectors for dropout/stuck/spike/drift/noise-burst + brake fade/degradation/load change + pressure-drift hard negative, seeded dataset generator (train/cal/test split by seed). Spike on the comma sample.
*Done when:* the same seed gives byte-identical output (test), every injector has a unit test checking its labelled interval, Run #04 and #09 are generated, and the comma spike has a go/no-go note in DECISIONS.md.
*Notes:* Physical faults act inside the model (`simulate(..., physical=[...])`), sensor faults rewrite channels after it. Pressure drift is an additive offset, so it also reads >0 at rest, which is what separates it from fade. Splits by seed: train 0–99, cal 100–139, test 140–199. `make data` writes 200 runs (~63 MB, gitignored). Run 09 is a long fade window (38–68 s) so several brake events fall inside it. The M1 detector sees run04 (dropout) and, as expected, nothing in run09 until M3. Comma spike: GO.

**M3 Residual engine, detection and rule baseline. ✅ done** All cross-checks, robust z-scoring, window merging, regime tracker (rolling brake gain + CUSUM), rule-based classifier, `engine.analyze()` returning `AnalysisResult`, event-level metrics.
*Done when:* FP ≤1/run on clean test runs; rule-baseline numbers come out of `make bench`; the end-to-end golden test passes.
*Notes:* 18 residuals (3 speed pairs with a physics slip correction, IMU vs speed slope, pressure at rest, disc-temperature model, per-channel noise level and spike), each z-scored with its own floor from `config/`. Regime tracker = brake gain per event vs a fixed healthy ratio + CUSUM, plus a re-acceleration mass estimate that separates load change from weak brakes. Schema is v2 (`Incident.evidence`, `AnalysisResult.regime_trace`). Clean-run FP is 0.0 on train, cal and test (only 15 clean test runs exist, not 50). The M1 `run01` sample was retired (2 channels cannot feed the full engine), run04 is the golden run. Known limits, reported by `make bench`: physical faults are only visible during braking (about 40% of load-change windows contain no brake event), and a hot disc stays faded after the injected window, so those score low at IoU 0.5 but high with any overlap.

**M4 Classifier, SHAP and conformal. ✅ done** Residual features, GBT (family → kind), SHAP per incident, split-conformal expected-signal band, `scripts/train.py`, full benchmark (GBT vs rules, coverage@90), CI benchmark step.
*Done when:* benchmark.md is generated in CI from test runs only; coverage@90 is reported with its observed value; models are committed and reproducible from seed.
*Notes:* SHAP's TreeExplainer only supports sklearn GBT for binary targets, so the kind level is one binary GBT per label (one-vs-rest) and SHAP explains the winning one. Family is a single binary GBT. Windows and the sensor channel still come from the cross-checks (odd one out). Trained on seeds 0-99 plus 1000 extra simulator seeds outside every split (chosen by grouped CV on training rows); calibration seeds 100-139 only set the conformal band; test seeds 140-199 are only scored. Schema v3 adds `Incident.shap` and `Incident.expected`. `make bench` compares rules and GBT on the same windows and reports coverage and band width per channel. Result, stated plainly in benchmark.md: GBT and rules are a tie on kind macro-F1 within the noise of ~65 test incidents, both 100% on sensor-vs-physical. CI regenerates data, retrains, checks conformal drift (`scripts/check_drift.py`, needs models/ committed), benchmarks and publishes.

**M5 Dossier. ✅ done** Verdict badges, expected line + band, SHAP bars, violated rule in plain English, synthetic/real labels, mobile layout, Run #04 + #09 + benchmark page published on Pages.
*Done when:* on a phone, the dropout-vs-fade story is clear in <10 s (checked on a real phone); works offline; no external requests (test greps the HTML for `http`).
*Notes:* `telltale site` (`make report`) builds index, run04, run09 and benchmark pages. plotly.js is inlined once per dossier (~5.2 MB each); index and benchmark pages carry no charts. Incident cards show verdict badge, `rule_violated` sentence (already plain English from `rules.py`, so no separate explanations file), measured vs expected line with conformal band, and SHAP bars. `benchmark.md` is converted by a small built-in function (no markdown dependency). Charts have dragmode off so one-finger drag scrolls the page. Verify caught a bug the tests missed: plotly.js was inlined with the overview chart, which sits below the cards, so card charts threw `Plotly is not defined`. It is now inlined once at the top of the page (test added). Checked in an emulated 360 px phone (no horizontal scroll, 3 charts render, verdict visible above the fold). Real-phone check done by Phyo.

**M6 Streamlit Replay Inspector. ✅ done** Scenario picker → zoomable timeline → "Why was this flagged?" panel, reusing `charts.py` and precomputed results.
*Done when:* deployed on Streamlit Community Cloud; cold load uses no shap/sklearn; the link is in the README.
*Notes:* `make report` also writes `app/data/<run>.parquet` + `.result.json` (committed, ~650 KB each pair; a test fails if they go stale). The app puts `../src` on `sys.path` and imports only `telltale.charts` and `schema` (test asserts shap/sklearn never load). `AnalysisResult.from_dict` added to `schema.py` (no field change, version stays 3). Streamlit added to `requirements-dev.txt` for `AppTest`. Live at https://telltale.streamlit.app/.

**M7a Real data (comma2k19). ✅ done** `scripts/extract_comma_sample.py` (one-off, not in CI, stdlib download into gitignored `data/raw/`), `config/car_comma.yaml` (`channels:` list, sigma floors measured on clean real segments), engine skips pressure/disc/brake-gain residuals when those channels are absent (bike output must stay byte-identical), sensor faults injected into real signals with the `sim/faults.py` injectors, rule classifier only (no GBT, no conformal band: both are tied to bike-simulator noise), per-run config in `site.py`, real run in the dossiers, index and Streamlit picker, labelled `source: real`, "real signals, injected faults, sensor faults only".
*Done when:* the real-data dossier is published and labelled; bike analysis output is unchanged; `make lint && make test` green.
*Notes:* see DECISIONS.md (M7a). Showcase segment `2018-07-29--16-37-17/4`, three injected faults (v_front dropout, v_gps drift, v_rear stuck) all found by the rules; sigma floors calibrated on the other 21 demo segments. Real run is in the dossiers, index and Streamlit picker via `make report`.

**M7b README and reproducibility. ✅ done** README (problem, demo, two buttons, architecture diagram, how to run, comma2k19 MIT attribution), `make readme` rewrites a marked block from `site/benchmark.json` (stamped with the commit; CI's page is the authority, no hard equality check), demo GIF, name finalised (Telltale; dist `telltale-telemetry`).
*Done when:* a clean clone + `make report` reproduces every published report (checked in a temp venv); README complete per the global rules.
*Notes:* README rewritten (problem, two badge buttons, screenshots, architecture diagram, real-data caveats, how to run, comma2k19 attribution). `make readme` (`scripts/update_readme.py`) fills the Results block from `site/benchmark.json` and stamps the commit; no equality check in CI. `scripts/clean_clone_check.sh` copies the would-be-committed files to a temp dir, builds a fresh venv there and runs `make data bench report readme lint test`. Demo GIF: not made (needs ffmpeg or Pillow, not installed, no new tools without asking); the README uses static screenshots of the dropout-vs-fade story instead. Verified: lint, 83 tests, clean-clone check passed, index and benchmark pages render on a phone viewport with no overflow.
