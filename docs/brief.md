# Telltale — Project Brief

> Telemetry forensics that answers one question per flagged event:
> **"Is the sensor lying, or is the physics changing?"**

*(Working name. In cars, a "telltale" is a dashboard warning lamp. Still need to check that the name is free on PyPI and GitHub.)*

## What it is
A Python tool that takes multi-channel test telemetry (motorcycle on a test bench or track), finds anomalous time windows, and says for each one:
- **Sensor fault** (dropout, stuck value, spike, drift, noise burst), or
- **Physical regime shift** (brake fade/thermal drift, mechanical degradation, load change)

…and then **explains why** and shows **what the signal should have looked like**.

## Core idea
Channels are linked by physics: front wheel speed, rear wheel speed, GPS speed and motion-sensor (IMU) acceleration should all agree, and brake pressure should predict deceleration.
- **Sensor fault**: one channel disagrees with its redundant estimates while the others still agree.
- **Physical shift**: several channels move *together* and stay consistent, but the physics parameters drift (e.g. less deceleration per bar as the brake discs heat up).

Detection and classification are built on these **cross-check residuals** rather than on raw values. This is the project's technical hook.

## Audiences
- **Recruiters / HR**: one click from the CV, works on a phone, understood in 5 seconds through plain-English verdict badges.
- **Engineers / interviewers**: architecture, honest benchmarks, tests, CI pipeline. It should feel like a real R&D tool.

## Outputs (what I want to ship)
1. **CLI**: e.g. `telltale analyze run.csv` prints a summary and generates a **single self-contained `report.html`** that opens in the browser automatically.
2. **HTML Dossier**: interactive, zoomable waveforms, red/amber shaded fault intervals, verdict badges (`SENSOR DROPOUT — Front Wheel Speed`), a "what it should have read" line with an uncertainty band, SHAP bars and the violated rule. Works offline, no CDN. A sample is hosted on **GitHub Pages**.
3. **Streamlit "Replay Inspector"**: one screen, not a KPI dashboard. Scenario picker → zoomable incident timeline → "Why did the model flag this?" panel. Deployed free on Streamlit Community Cloud.
4. **GitHub README**: GIF at the top, two buttons (Dossier / Inspector), architecture diagram, benchmark table.
5. **CI pipeline**: tests → benchmark → build report → deploy to Pages. This literally shows the "auto-generated post-mortem report" workflow that test teams use.

## Pre-loaded scenarios
- Test Run #04: Front Wheel Speed Sensor Dropout (synthetic)
- Test Run #09: Brake Fade / Thermal Drift (synthetic)
- One real public dataset. SKAB is a water-pump rig (rotor imbalance, valve anomalies), *not* bearing degradation. For bearings, use NASA IMS or CWRU.

## Key method choices (to discuss)
- Synthetic bike simulator with **labelled fault injection** (deterministic seeds) gives the ground truth.
- Physics rules and sensor limits in a config file (`bike_sensors.yaml`).
- Uncertainty via **conformal prediction** ("90% interval", not "±2σ").
- Classifier: gradient-boosted trees on residual features + SHAP, compared against a simple rule-based baseline.
- "Expected signal" line: rebuilt from the redundant sensors for the bike data; for the real dataset it's data-driven and labelled that way.

## Principles
- **Honesty**: always label synthetic data as synthetic, and generate the benchmark numbers rather than hand-writing them.
- **One engine**: CLI, report and app all use the same analysis function and the same charts.
- **Fast for visitors**: the static report loads instantly, and the app uses precomputed results.
- **Small scope**: no PDF, databases, deep learning or multi-page dashboards in v1.

## Success looks like
- A recruiter opens the link on a phone and gets the dropout-vs-brake-fade story in under 10 seconds.
- An engineer can clone the repo, run one command and get the same report.
- The benchmark shows detection quality, fault-vs-physical accuracy and calibrated uncertainty, all on runs the model didn't train on.

## Open questions for kick-off
- Final name?
- Which real dataset (SKAB vs a bearing dataset)?
- How realistic does the bike simulator need to be?
- Plotly vs Vega-Lite for the charts (report file size vs features)?
- Milestone order and what counts as the MVP.
