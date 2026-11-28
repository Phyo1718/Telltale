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
