# Telltale

For each flagged window in vehicle telemetry: is **the sensor lying, or is the physics changing**? Telltale cross-checks redundant channels, explains the verdict and shows the expected signal.

**Status: M2 done.** Seeded synthetic bike simulator (drag, brake with disc temperature and fade, slip, noise) plus a labelled fault library: 5 sensor faults, 3 physical faults and a pressure-drift hard negative. Detection is still the M1 residual (`v_front − v_rear`), so only wheel-speed faults are caught. Classifier, benchmark and app come later (see `PLAN.md`).

## Demo
Report (GitHub Pages): https://phyo1718.github.io/Telltale/

## Run
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt && pip install -e .
make data      # data/samples/run01,04,09 (committed) + 200 seeded runs in data/generated/
telltale analyze data/samples/run04.parquet   # sensor dropout
telltale analyze data/samples/run09.parquet   # brake fade (not detected yet, M3)
make lint && make test
```

## Results
- Report size (single offline file, plotly.js inlined): **4.8 MB** (4.85 MB decimal; `ls` shows 4.6M MiB) (measured locally, M1).
- No benchmark yet; numbers will come only from `make bench` / CI (M3+).
