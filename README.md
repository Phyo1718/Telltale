# Telltale

For each flagged window in vehicle telemetry: is **the sensor lying, or is the physics changing**? Telltale cross-checks redundant channels, explains the verdict and shows the expected signal.

**Status: M3 done.** Seeded synthetic bike simulator plus a labelled fault library (5 sensor faults, 3 physical faults, a pressure-drift hard negative). `telltale.engine.analyze()` now cross-checks the redundant channels, tracks the brake gain per brake event (CUSUM), and a rule-based classifier says *sensor vs physical*, which channel and which fault, with the rule it applied. The ML classifier, SHAP and confidence bands come in M4, the polished dossier in M5, the app in M6 (see `PLAN.md`).

## Demo
Report (GitHub Pages): https://phyo1718.github.io/Telltale/

## Run
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt && pip install -e .
make data      # data/samples/run04,09 (committed) + 200 seeded runs in data/generated/
telltale analyze data/samples/run04.parquet   # sensor dropout
telltale analyze data/samples/run09.parquet   # brake fade (physical)
make bench     # rule-baseline benchmark on the held-out test runs -> site/benchmark.md
make lint && make test
```

## Results
- Report size (single offline file, plotly.js inlined): **4.8 MB** (4.85 MB decimal; `ls` shows 4.6M MiB) (measured locally, M1).
- Benchmark (rule baseline, synthetic, held-out test runs): run `make bench`, it writes `site/benchmark.md` and `site/benchmark.json`. Numbers are not copied here by hand; CI publishes them from M4.
