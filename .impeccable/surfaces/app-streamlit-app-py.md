---
version: 1
slug: "app-streamlit-app-py"
primary_target: "app/streamlit_app.py"
related_targets: ["src/telltale/report/templates/base.html.j2","app/pages/1_Whos_lying.py"]
---

# Surface brief: Telltale shell (Streamlit app + dossier pages)

Mode: Operate (app), Read (dossier). Audience: recruiters and interviewers, phone and desktop equally.

## Direction contract
THESIS: Every flagged window is an exhibit in an incident docket: numbered, with a finding and the rule it cites. Refuses the dashboard of metric cards.
OWN-WORLD: Docket grey-ink (#101828) header and rules, off-white paper (#fafaf7), sensor red (#b42318) and physical blue (#175cd3) each paired with a tint and a drawn shape (diamond vs circle) so colour never carries the verdict alone. System sans, ui-monospace tabular figures for ids, times and channels. Double rule under case titles, ruled finding tables, exhibit labels EX-n.
STORY: A visitor sees which case they are in and its source, picks an exhibit, and reads finding, verdict and cited rule beside the evidence chart. They believe the tool because provenance and failures are visible.
FIRST VIEWPORT: Ink case bar (name, run title, source badge); left exhibit list (EX-n, window, verdict shape + label); right selected exhibit: title with double rule, chart, finding table (finding, verdict, cited rule). On phone the list becomes a stacked list above the exhibit. Primary action: choosing an exhibit (or, in the game, the two verdict buttons).
FORM: Pick card "Incident Docket" (model-pick), seed: 99e7852ad8e5c4e0 (card chosen by the user, kind pick).
FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.

## Open decisions
Streamlit page naming via st.navigation vs file names (tests must stay unchanged).
