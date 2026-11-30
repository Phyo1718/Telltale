# PLAN — Telltale v2

Status: **v2 proposed**. v1 (M1–M7, complete) is archived in `docs/v1/PLAN.md` and `docs/v1/DECISIONS.md`. v2 milestones restart at M1. Rationale: `DECISIONS.md`.

## Goal
v1 proves the method, but a visitor has to read to get it. v2 lets recruiters and interviewers *test the claim themselves* in 30–90 s: make the call first, then see the engine's answer, watch the method run, and try their own data.

## Non-goals (v2)
Accounts, storing uploads, live streaming, deep learning, GBT/SHAP inside the app (uploads use rules only), new fault physics.

## Design
**Architecture.** Unchanged core: `engine.analyze()` stays the only analysis path and `charts.py` the only chart module. New: a build step writes `app/data/game.json` (rounds from test-seed incidents) next to the existing precomputed results. The Streamlit app gains pages (Game, Inspector, Upload) that read those files and call `charts.py`. Upload is the one live path: it runs the rule engine in memory. Pages ports come after the Streamlit versions settle.

```mermaid
flowchart LR
  RES[(result.json + parquet, test seeds)] --> GB[build game.json]
  GB --> APP
  RES --> APP[Streamlit: Game / Inspector / Upload]
  UP[uploaded CSV/Parquet] --> ENGR[engine.analyze, rules only, in memory]
  ENGR --> APP
  CH[charts.py] --> APP
  CH --> REP[dossier on Pages]
```

**Folder changes.** `app/pages/` (game, inspector, upload), `app/data/game.json`, `.streamlit/config.toml` (theme), `src/telltale/game.py` (pure round builder), `src/telltale/theme.py` (design tokens shared by app and dossier CSS), `docs/v1/`.

**Data model.** `GameRound {run_id, t_start, t_end, truth_family, truth_kind, engine_family, engine_kind, rule_text, hard_negative: bool}` (a list in `game.json`, with `version`). Schema v4 (M4): `AnalysisResult.residual_trace` (downsampled per-residual z). Uploads reuse `Run` with `source: uploaded`.

**Key risks and early tests**
| Risk | Early test |
|---|---|
| Streamlit multipage + Cloud cold start gets slow | M1 deploys one page; measure cold load, no sklearn/shap import |
| Game reveals drift from published results | Test: every round's verdict equals the stored result.json |
| engine.py pulls sklearn at import (blocks upload) | M6 first step: lazy import, golden test stays byte-identical |
| Uploaded telemetry contains personal GPS | Memory-only, size cap, UI warning (M6) |
| Design pass restyles tests/golden output | Theme touches CSS/config only, never result files |

## Milestones (one session each; `/verify` at the end of each)

- [x] **M1 Walking skeleton: one-round game, deployed.** `src/telltale/game.py` builds rounds from test-seed incidents; `make report` writes `app/data/game.json`; one Streamlit page shows one round (chart without verdict, two buttons, reveal with verdict + rule sentence).
  *Done when:* page live on Streamlit Cloud; reveal equals the stored result.json verdict (test); `game.json` staleness test; no shap/sklearn import on cold load; `make lint && make test` green.
  *Status:* done, merged in PR #10 (Streamlit Cloud deploys from `main`; the live game page was not checked by me, only that the app root answers). Notes: rounds come from `make game` (`scripts/build_game.py`, 6 of the 60 test seeds, seed 0, one per truth kind first); game.json is 123 KB and holds only a ±6 s window per round. Page is `app/pages/1_Whos_lying.py` (it cycles through the 6 rounds). The staleness test checks that every stored round is reproduced by a rebuild of its seed. The sidebar still says "streamlit app / Whos lying": fixed in M2.
- [x] **M2 Design identity (`/impeccable`).** One visual identity (tokens in `theme.py`, `.streamlit/config.toml`, dossier/index CSS): sensor, physical and healthy colours, type, spacing, mobile layout. Restyle M1 page and the dossier index.
  *Done when:* app and dossier share tokens (test greps both for the same values); contrast checked for the verdict colours; phone viewport has no horizontal scroll; all existing tests unchanged and green.
  *Status:* done. Direction **Incident Docket** (ink bar, paper ground, numbered exhibits EX-n, finding/verdict/cited-rule table, sensor = diamond + red, physical = ring + blue). Tokens in `src/telltale/theme.py` feed the dossier CSS, Streamlit (`app/ui.py`, `.streamlit/config.toml`) and `charts.py`; `tests/test_theme.py` checks AA contrast, shape-not-colour verdicts and shared tokens. `PRODUCT.md`, `DESIGN.md` and `.impeccable/design.json` written. Verified: 100 tests, detector clean, 360 px no horizontal scroll on index, run09, run_comma, benchmark, Inspector and game. The finish review ran in-thread (the dedicated reviewer agent is not available here): it found the index lacked verdict shapes, the app's exhibit labels lacked the verdict words, the GPS line was under 3:1 and the legend overlapped the axis title on a phone; all four fixed. Not checked: a real phone. The only existing test edited is the M1 `test_game` (the case bar now contains the word "Telltale").
- [x] **M3 Full game.** 5 rounds, score, hard negatives (pressure drift vs fade), SHAP bars and expected band in the reveal, replay button.
  *Done when:* 5 rounds playable end to end (`AppTest`); at least 1 hard-negative round per game; the same seed gives the same rounds; checked on a real phone.
  *Status:* done except the real-phone check. Notes: `game.json` is now a pool of 12 rounds (test seeds only, 4 hard negatives, `make game`); `telltale/gameplay.py` (light, no engine) deals 5 per game with the deal number as the seed (deal 0 on load, "Play again" = next deal), always at least one hard negative, no repeats; score screen shows You X of 5 and Telltale Y of 5 with a note that it is not the benchmark. "Replay" is built as Play again with a new deal. Telltale scores 5/5 on every deal because the engine is 100% on sensor-vs-physical in the benchmark; that is stated, not hidden. Verified in a real browser at 390 px (5 rounds, summary, no horizontal scroll) and by `AppTest` (103 tests, lint clean).
- [x] **M4 Show the method.** Verdict timeline strip, cross-check fingerprint grid and replay slider (shared `charts.py`, app and dossier). Schema v4 adds the downsampled residual trace (bump `version`, update golden test).
  *Done when:* in run04 the replay crosses the threshold at the stored incident start (test on data); strip and fingerprint render in dossier and app; result size growth recorded in the README.
  *Status:* done. Replay slider is Streamlit-only (Pages port stays in the backlog); the dossier gets the strip and a fingerprint per exhibit. Notes: schema v4 `residual_trace` = |z| max-pooled in 0.5 s bins for all 17 bike residuals (the earlier "18" was wrong) plus each detector's threshold, ~23 KB per bike run; v3 result files still load (`from_dict` defaults to an empty trace). Replay picks the strongest cross-check in the incident's evidence, on a log |z| axis because a dropout reaches |z| of hundreds; for physical incidents it replays the brake-gain events (no residual crosses there, the regime tracker does) and its crossing is the first flagged brake event, later than the widened incident start. Verified by tests on data (run04 crosses at 39.75 s vs incident start 39.76 s, 114 tests) and in a browser at 360 px (dossier and Inspector, no horizontal scroll). The slider was also driven in a real browser (mouse drag to 42.26 s showed the crossing marker). Not checked: real phone.
- [x] **M5 "What it got wrong" page.** Every benchmark miss and misclassification with chart and the misleading rule or SHAP value.
  *Done when:* page count equals the misses in `benchmark.json` (test); linked from the index and README.
  *Status:* done. `benchmark.collect_errors` records every miss under the IoU protocol (missed: no IoU>=0.5 match, split into never overlapped / found with the wrong window; misclassified: matched but wrong family or kind; false alarm: overlaps no fault); `evaluate` returns them with `errors_by_type`, `make bench` attaches a small data window per error to `benchmark.json` (about 0.5 MB per method), `make report` builds `what-it-got-wrong.html` (6.4 MB, plotly.js inlined once) from the shipped method (GBT, else rules). On the current test runs the GBT has 39 errors (34 missed, 3 wrong kind, 2 false alarm; rules 41); the page shows all of them and a test checks the card count against the stored errors and the miss count against recall. Linked from the index, the nav and the README (no count typed there). Checked in a browser at 1280 and 360 px (no horizontal scroll). The shared window slicer moved to `telltale/windows.py`. Not checked: real phone. CI already runs bench before report, so the page is published.
- [x] **M6 Bring your own data.** `engine.py` imports `Bundle` lazily; upload page (CSV/Parquet ≤5 MB, bike or car config, column check), rules-only analysis in memory, shared charts, labelled `source: uploaded`. Ask before adding `pyyaml` to `app/requirements.txt`.
  *Done when:* uploading `data/samples/run04.parquet` equals the CLI rules path (test); bad or oversize file gives a readable error; upload path imports no sklearn/shap (test); UI and README say nothing is stored.
  *Status:* done except the real-phone check and a live Streamlit Cloud check (the real uploader was driven in a browser at 390 px: a CSV missing a column shows the error, a good CSV shows the run04 dropout with `source: uploaded`, no horizontal scroll). Notes: `engine.py` imports `Bundle` only under `TYPE_CHECKING` (importing the engine no longer loads sklearn). `telltale/upload.py` is pure (bytes in, result out): size cap 5 MB (also `maxUploadSize` in `.streamlit/config.toml`), 250 to 60 000 rows, needed columns by layout, numeric and finite, `t` strictly increasing, 50 Hz step within 20%; every failure is a one-line `UploadError`. Page `2_Your_data.py` keeps the result in `st.session_state` only (never `st.cache`, which is shared across visitors) and has a "try a sample run" button for visitors without data. `ui.render_case` is the Inspector body, now shared. `RunMeta.source` also allows `uploaded` (type only, schema version unchanged). `pyyaml>=6` added to `app/requirements.txt` (approved). Tests: upload equals the CLI rules path for bike (parquet) and car (csv), 11 bad-input cases, no sklearn/shap on the upload path or the page.

**Backlog (unscheduled):** fault lab with precomputed grid and detection-limit curve; Pages port of game and replay (inline JS, offline); "Decisions I'd defend" Q&A page; per-incident deep links and OG preview images; fault gallery; confusion heatmap; second-opinion badge; live README badges; GPS-lag explainer.
