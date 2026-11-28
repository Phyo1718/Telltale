# Telltale

For each flagged window in vehicle telemetry: is **the sensor lying, or is the physics changing**? Telltale cross-checks redundant channels, explains the verdict and shows the expected signal.

**Status: M4 done.** `telltale.engine.analyze()` cross-checks the redundant channels, tracks the brake gain (CUSUM) and finds incident windows. A gradient-boosted classifier (one binary GBT per label, so SHAP works) says *sensor vs physical* and which fault, with a model score and the top SHAP features. Each incident also carries the signal that *should* have been read, with a split-conformal 90% band. The rule classifier stays as the baseline. Dossier polish comes in M5, the app in M6 (see `PLAN.md`).

## Demo
Report (GitHub Pages): https://phyo1718.github.io/Telltale/

## Run
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt && pip install -e .
make data      # data/samples/run04,09 (committed) + 200 seeded runs in data/generated/
telltale analyze data/samples/run04.parquet   # sensor dropout
telltale analyze data/samples/run09.parquet   # brake fade (physical)
make train     # trains the GBT + conformal band from seeds -> models/ (committed)
make bench     # rules vs GBT + band coverage on the held-out test runs -> site/benchmark.md
make lint && make test
```

## Results
- Report size (single offline file, plotly.js inlined): **4.8 MB** (4.85 MB decimal; `ls` shows 4.6M MiB) (measured locally, M1).
- Benchmark (rules vs GBT, band coverage, synthetic, held-out test runs): run `make bench`; it writes `site/benchmark.md` and `site/benchmark.json`. CI regenerates and publishes it. Numbers are not copied here by hand.
