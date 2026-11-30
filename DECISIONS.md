# DECISIONS — Telltale v2

Status: **proposed** (awaiting approval). ⚠ = hard to change later. v1 decisions: `docs/v1/DECISIONS.md` (still in force unless changed here).

| Area | Options (trade-off) | Pick + why |
|---|---|---|
| Front end | Streamlit only · Pages JS only · both | **Streamlit first, Pages ports later.** State and widgets are cheap in Streamlit; Pages needs inline JS under the no-http test. Port once the interaction is settled. |
| ⚠ "App never runs the model" | keep strict · allow upload | **Allow upload, rules only.** The app runs the rule engine in memory and never loads the GBT, SHAP or conformal files. Keeps it light; the GBT and band are tied to bike-simulator noise anyway (v1 M7a). |
| ⚠ Upload privacy | store · memory only | **Memory only**, never written or logged, ≤5 MB, UI warns against personal drives (GPS). GDPR: minimise. |
| Engine import | leave · lazy `Bundle` | **Lazy import under `TYPE_CHECKING`.** `engine.py` pulls sklearn at import today, which blocks the app. Golden test guards byte-identical bike output. |
| Game rounds | live random · precomputed | **Precomputed from test seeds** into `game.json`, picked with an explicit seeded `Generator`. Reveal equals published results; no training leakage; includes hard negatives. |
| Design | per-widget styling · shared tokens | **Shared tokens** (`theme.py` → Streamlit theme + dossier CSS), designed once with `/impeccable` in M2 before more widgets. |
| Residual trace (⚠ schema) | recompute in app · store downsampled | **Store downsampled in the result (schema v4, M4).** The app must not import the residual engine for precomputed runs. Size growth is measured, not assumed. |
| Plot library | Plotly only · add Altair | **Plotly only**, through `charts.py`. |
| New dependencies | add freely · ask | **Ask every time.** Known: `pyyaml` for the app (M6). Nothing else planned. |
| Testing | UI screenshots · data-level tests | **Data-level tests** (verdicts, thresholds, counts) plus `AppTest` flows. No pixel tests. |

## Honesty rules carried into v2
- Game and Inspector show `source: synthetic | real` on every round.
- Game score is not a benchmark. Benchmark numbers still come only from `make bench` or CI.
- Uploaded runs are labelled `uploaded, rules only, no expected band`.
- "What it got wrong" lists failures from `benchmark.json`, not hand-picked.

## M4 decisions (2026-11-29)
- **Max-pooled |z| in 0.5 s bins, not the 50 Hz series.** Mean-pooling would hide a 20 ms spike; max-pooling keeps "fired" meaning the same as in the detector. Rounded to 0.1, about 23 KB per bike run.
- **Thresholds ride in the trace** so the app never needs the config to draw the line.
- **Physical incidents replay brake-gain events, not a residual.** No cross-check residual fires for a fade (the regime tracker does), so a fake residual replay would mislead. The slider is honest about this in its label.
- **Replay is Streamlit-first.** The dossier is static (strip + fingerprint); an inline-JS slider is the Pages port in the backlog.
- **Log axis for the replay.** A dropout reaches |z| of hundreds, so a linear axis flattened the threshold into the floor.

## M5 decisions (2026-11-29)
- **Misses are defined by the existing IoU 0.5 protocol, not a new one.** Missed = a fault with no match; misclassified = a matched pair with the wrong family or kind; false alarm = an incident overlapping no fault. A missed fault that the engine did overlap is kept and labelled "found, window overlaps too little", because hiding the 17 of those would flatter the engine and the split is what the benchmark itself reports (IoU vs any-overlap).
- **"What misled it" only says what the stored data shows.** For a miss with no incident it names the closest cross-check and how far it got (|z| / threshold from the residual trace); for wrong kinds and false alarms it quotes the cited rule and the top SHAP drivers. The one general explanation, that physical faults only show while braking, is a documented limit and is labelled as such.
- **The page is built from benchmark.json, so it cannot drift from the benchmark.** `make bench` attaches the data windows; if they are absent the page is skipped.
- **Shipped method only on the page (GBT, else rules).** Both methods' errors are in benchmark.json.

## M6 decisions (2026-11-30)
- **Session state, not `st.cache`, holds the uploaded run.** The cache is shared across visitors and outlives the session; session state dies with the tab, which is what "nothing stored" means.
- **Validate before analysing, one readable line per failure.** Rate, size and column checks live in `upload.py` (pure, testable); the page only shows the message.
- **`source: uploaded` widens a type, not the schema.** No stored field changed, so `SCHEMA_VERSION` stays 4.
- **Sample button reuses the upload path** (run04 bytes through `analyze_upload`), so a visitor without data tests the real flow.

