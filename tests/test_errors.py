import json
import re
from pathlib import Path

import pandas as pd

from telltale import charts, engine, io
from telltale.benchmark import collect_errors, evaluate
from telltale.report.render import ERRORS_PAGE, errors_html
from telltale.report.site import build_site
from telltale.schema import AnalysisResult, Incident, InjectedFault, RunMeta
from telltale.sim.scenarios import build_run
from telltale.windows import window

ROOT = Path(__file__).resolve().parents[1]
CFG = io.load_config(ROOT / "config/bike_sensors.yaml")


def _runs(seeds):
    out = []
    for s in seeds:
        df, meta, faults = build_run(s, CFG)
        out.append((df, engine.analyze(df, meta, CFG, None), faults))
    return out


def _with_windows(runs):
    errors = []
    for df, res, faults in runs:
        for e in collect_errors(res, faults):
            spans = [x for x in (e["incident"], e["fault"]) if x]
            e["window"] = window(
                df, min(x["t_start"] for x in spans), max(x["t_end"] for x in spans)
            )
            errors.append(e)
    return errors


def test_error_counts_match_the_benchmark_numbers():
    runs = _runs(range(140, 150))
    rep = evaluate([(res, faults) for _, res, faults in runs])
    by = rep["errors_by_type"]
    d = rep["detection"]
    # misses = faults not found at IoU 0.5, exactly what recall counts
    assert by.get("missed", 0) == round(rep["n_faults"] * (1 - d["recall"]))
    assert sum(by.values()) == len(rep["errors"])
    # a false alarm is an unmatched incident that overlaps no fault, so at most all unmatched ones
    assert by.get("false_alarm", 0) <= round(d["false_incidents_per_run"] * rep["n_runs"])


def test_collect_errors_classifies_each_kind():
    meta = RunMeta("r", "r", "synthetic", 1)
    fault = InjectedFault("dropout", "sensor", "v_front", 10.0, 14.0)

    def inc(t0, t1, family="sensor", kind="dropout", channel="v_front"):
        return Incident(1, t0, t1, channel, family, kind, None, "rule", {}, {}, None)

    nothing = AnalysisResult(meta, [], {})
    assert [e["type"] for e in collect_errors(nothing, [fault])] == ["missed"]
    late = AnalysisResult(meta, [inc(13.5, 20.0)], {})  # overlaps, IoU far below 0.5
    (e,) = collect_errors(late, [fault])
    assert e["type"] == "missed" and e["incident"] and e["iou"] < 0.5
    wrong = AnalysisResult(meta, [inc(10.0, 14.0, "physical", "brake_fade", "brake")], {})
    assert [e["type"] for e in collect_errors(wrong, [fault])] == ["misclassified"]
    spurious = AnalysisResult(meta, [inc(30.0, 32.0)], {})
    assert [e["type"] for e in collect_errors(spurious, [])] == ["false_alarm"]
    good = AnalysisResult(meta, [inc(10.0, 14.0)], {})
    assert collect_errors(good, [fault]) == []


def test_page_has_one_card_per_error_and_stays_offline():
    errors = _with_windows(_runs(range(140, 146)))
    assert errors
    by_type: dict = {}
    for e in errors:
        by_type[e["type"]] = by_type.get(e["type"], 0) + 1
    html = errors_html(errors, by_type)
    assert len(re.findall(r'id="error-\d+"', html)) == len(errors)
    assert f"{len(errors)} in total" in html
    markup = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.S)
    assert "http" not in markup


def test_site_links_the_page_only_when_benchmark_errors_exist(tmp_path):
    errors = _with_windows(_runs(range(140, 143)))
    by = {"missed": sum(e["type"] == "missed" for e in errors)}
    bench = tmp_path / "benchmark.md"
    bench.write_text("# Benchmark\n")
    (tmp_path / "benchmark.json").write_text(
        json.dumps({"methods": {"rules": {"errors": errors, "errors_by_type": by}}})
    )

    def build(out):
        build_site(ROOT / "data/samples", out, ROOT / "config/bike_sensors.yaml", None, None, bench)

    build(tmp_path / "with")
    page = (tmp_path / "with" / ERRORS_PAGE).read_text()
    assert len(re.findall(r'id="error-\d+"', page)) == len(errors)
    assert ERRORS_PAGE in (tmp_path / "with" / "index.html").read_text()
    assert ERRORS_PAGE in (tmp_path / "with" / "run04.html").read_text()  # in the nav too
    (tmp_path / "benchmark.json").write_text(json.dumps({"methods": {"rules": {"errors": []}}}))
    build(tmp_path / "without")
    assert not (tmp_path / "without" / ERRORS_PAGE).exists()


def test_error_figure_outlines_the_fault_and_shades_only_a_real_incident():
    (e,) = [
        e for e in _with_windows(_runs([142])) if e["type"] == "missed" and e["incident"] is None
    ][:1]
    fig = charts.error_figure(pd.DataFrame(e["window"]), e)
    dashed = [s for s in fig.layout.shapes if s.line.dash == "dash"]
    assert dashed  # the injected fault is outlined
    assert not [s for s in fig.layout.shapes if s.line.width == 0]  # no "flagged" shading
