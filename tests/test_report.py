import re
from pathlib import Path

import pytest

from telltale import charts, engine, io
from telltale.report.render import md_to_html
from telltale.report.site import build_site

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config" / "bike_sensors.yaml"
CAR = ROOT / "config" / "car_comma.yaml"
MODEL = ROOT / "models" / "classifier.joblib"


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    bench = out / "bench.md"
    bench.write_text("# Benchmark\n\n- a `b`\n\n| x | y |\n|---|---|\n| 1 | 2 |\n")
    build_site(ROOT / "data" / "samples", out, CFG, CAR, MODEL, bench)
    return out


def test_all_pages_offline(site):
    pages = sorted(site.glob("*.html"))
    assert {p.name for p in pages} == {
        "index.html",
        "run04.html",
        "run09.html",
        "run_comma.html",
        "benchmark.html",
    }
    for p in pages:
        markup = re.sub(r"<script[^>]*>.*?</script>", "", p.read_text(), flags=re.S)
        assert "http" not in markup, p.name
        assert "<script src" not in p.read_text()


def test_dossier_story(site):
    r4, r9 = (site / "run04.html").read_text(), (site / "run09.html").read_text()
    assert "SENSOR FAULT" in r4 and "v_front sensor is lying" in r4
    assert "PHYSICAL SHIFT" in r9 and "brake fade" in r9
    assert "source: synthetic" in r4 and "source: synthetic" in r9
    assert "What drove this call" in r9


def test_charts_none_without_data():
    df, meta = io.load_run(ROOT / "data/samples/run04.parquet")
    res = engine.analyze(df, meta, io.load_config(CFG), None)  # rules only: no shap/expected
    inc = res.incidents[0]
    assert charts.shap_figure(inc) is None
    assert charts.incident_figure(df, inc) is not None
    assert not [t for t in charts.incident_figure(df, inc).data if t.name == "should have read"]


def test_md_to_html_escapes_and_tables():
    h = md_to_html("## T <b>\n\n| a | b |\n|---|---|\n| 1 | `c` |\n")
    assert "&lt;b&gt;" in h and "<th>a</th>" in h and "<code>c</code>" in h


def test_plotly_loaded_before_first_chart(site):
    for name in ("run04.html", "run09.html"):
        h = (site / name).read_text()
        assert h.count("window.PLOTLYENV") >= 2
        assert h.index("Plotly.newPlot") > h.index("plotly.js v")


def test_real_run_page_is_labelled_and_honest(site):
    h = (site / "run_comma.html").read_text()
    assert "source: real" in h and "Real signals, injected faults, sensor faults only" in h
    assert (
        "model score 0" not in h and "model score 1" not in h and "What drove this call" not in h
    )  # rules only
    assert "the other sensors" in h
    assert "source: real" in (site / "index.html").read_text()
