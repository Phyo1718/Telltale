# Telltale — project rules

Telemetry forensics: for each flagged window, decide **sensor fault vs physical regime shift**, explain why, and show the expected signal.
Plan: `PLAN.md` (v2, work one milestone at a time). Rationale: `DECISIONS.md`. v1 archive: `docs/v1/`. Original brief: `docs/brief.md` (do not edit).

## Stack
- Python 3.11+, `.venv`, `requirements.txt` (+ `requirements-dev.txt`) with `>=` lower-bound pins, not strict `==`; package metadata in `pyproject.toml` (src layout, dist name `telltale-telemetry`, import `telltale`).
- numpy, pandas, pyarrow, scikit-learn, shap, plotly, jinja2, pyyaml, typer. Dev: pytest, ruff.
- App: Streamlit with its own light `app/requirements.txt` (no shap/sklearn).
- CI/deploy: GitHub Actions → GitHub Pages. App on Streamlit Community Cloud.
- No new dependencies without asking.

## Commands
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt && pip install -e .
make lint        # ruff check . && ruff format --check .
make test        # pytest -q
make data        # scripts/generate_dataset.py (seeded → data/generated/)
make train       # scripts/train.py → models/
make bench       # benchmark on test runs → site/benchmark.{md,json}
make report      # build all dossiers → site/
telltale analyze data/samples/run04.parquet   # summary + report.html, opens browser
streamlit run app/streamlit_app.py
```

## Architecture rules
- **One engine:** all analysis goes through `telltale.engine.analyze()`. The CLI, report, app and benchmark only consume `AnalysisResult`.
- **One chart module:** Plotly figures are built only in `charts.py`, and the report and app both use it.
- `schema.py` dataclasses are the contract. Change them on purpose, bump `version`, and update the golden test.
- Engine code is pure (no I/O, no printing). I/O lives in `io.py`, `cli.py`, `report/` and `scripts/`.
- Physics rules, thresholds and sensor limits live in `config/*.yaml`, not in code.
- The app never loads the GBT, SHAP or conformal artefacts. It reads precomputed results and, for uploads only, runs the rule engine in memory (no sklearn/shap, nothing stored). See DECISIONS.md v2.

## Honesty rules
- Every run carries `source: synthetic | real`, and the UI always shows it.
- Benchmark numbers come only from `make bench` or CI. Never hand-write metrics in the README.
- Split train/cal/test **by run seed**, never by window.
- Real data = "real signals, injected faults". Say so wherever it appears.

## Conventions
- Determinism: every random call takes an explicit `np.random.Generator` from a seed.
- Units in names where ambiguous (`v_front_mps`, `p_brake_bar`, `T_disc_c`), SI internally.
- Type hints on public functions. Docstrings only where the physics/why isn't obvious.
- Tests mirror `src/` layout. New injector/residual ⇒ new unit test.
- Report must stay a single offline file: no CDN or external URLs (a test enforces this).
- Committed data files <5 MB each. `data/generated/` and `site/` are gitignored.
- Conventional commits. Commit only when asked.

## Done means
`make lint && make test` green, the milestone's "done when" in PLAN.md met, README updated if user-facing behaviour changed, and `/verify` run before committing or starting the next milestone.
