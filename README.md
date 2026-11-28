# Telltale

For each flagged window in vehicle telemetry: is **the sensor lying, or is the physics changing**? Telltale cross-checks redundant channels, explains the verdict and shows the expected signal.

**Status: M1 walking skeleton.** Synthetic data only; one residual (`v_front − v_rear`), one fault (dropout). The classifier, other faults, benchmark and app come in later milestones (see `PLAN.md`).

## Demo
Report (GitHub Pages): _URL added once Pages is enabled and CI has deployed._

## Run
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt && pip install -e .
make data      # data/samples/run01.parquet (seeded)
telltale analyze data/samples/run01.parquet
make lint && make test
```

## Results
- Report size (single offline file, plotly.js inlined): **4.8 MB** (measured locally, M1).
- No benchmark yet; numbers will come only from `make bench` / CI (M3+).
