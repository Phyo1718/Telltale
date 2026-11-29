import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from telltale import charts, detect, io
from telltale.report.render import dossier_html
from telltale.schema import SCHEMA_VERSION, AnalysisResult

ROOT = Path(__file__).resolve().parents[1]
CFG = io.load_config(ROOT / "config/bike_sensors.yaml")


def _result(name):
    df = pd.read_parquet(ROOT / f"app/data/{name}.parquet")
    return df, io.load_result(ROOT / f"app/data/{name}.result.json")


def test_pooled_trace_keeps_a_short_spike_and_the_threshold():
    t = pd.Series(np.arange(0, 10, 0.02))
    z = np.zeros(len(t))
    z[250] = 40.0  # one 20 ms spike inside a 0.5 s bin
    tr = detect.pooled_trace(t, pd.DataFrame({"r_front_rear_mps": z}), CFG)
    assert max(tr["z"]["r_front_rear_mps"]) == 40.0
    assert tr["threshold"]["r_front_rear_mps"] == CFG["detect"]["z_threshold"]
    assert len(tr["t"]) == len(tr["z"]["r_front_rear_mps"]) == 20


def test_schema_v4_round_trips_and_v3_files_still_load():
    _, res = _result("run04")
    assert res.version == SCHEMA_VERSION == 4 and res.residual_trace["t"]
    assert AnalysisResult.from_dict(json.loads(json.dumps(res.to_dict()))) == res
    old = res.to_dict() | {"version": 3}
    del old["residual_trace"]
    assert AnalysisResult.from_dict(old).residual_trace == {}


def test_replay_crosses_the_threshold_at_the_stored_incident_start():
    """On data: run04's dropout crosses its threshold in the bin that holds the incident start."""
    _, res = _result("run04")
    inc = res.incidents[0]
    series = charts.replay_series(res, inc)
    assert series["kind"] == "residual"
    cross = charts.first_crossing(series, inc.t_start - 4, inc.t_end + 4)
    assert abs(cross - inc.t_start) <= res.residual_trace["bin_s"]


def test_replay_reveals_only_up_to_t_now():
    _, res = _result("run04")
    inc = res.incidents[0]
    series = charts.replay_series(res, inc)
    early = charts.replay_figure(series, inc, inc.t_start - 1)
    late = charts.replay_figure(series, inc, inc.t_end)
    assert max(early.data[0].x) <= inc.t_start - 1 < max(late.data[0].x)
    assert not any(a.text == "crossed" for a in early.layout.annotations)
    assert any(a.text == "crossed" for a in late.layout.annotations)


def test_physical_incident_replays_the_brake_gain_events():
    _, res = _result("run09")
    inc = res.incidents[0]
    series = charts.replay_series(res, inc)
    assert series["kind"] == "regime" and any(series["shift"])
    assert charts.first_crossing(series, inc.t_start - 4, inc.t_end + 4) is not None


def test_strip_draws_each_incident_with_a_non_colour_cue():
    _, res = _result("run_comma")
    fig = charts.verdict_strip_figure(res)
    assert len(fig.data) == len(res.incidents) == 3
    assert all(b.marker.pattern.shape == "" for b in fig.data)  # sensor faults are solid
    _, r9 = _result("run09")
    assert charts.verdict_strip_figure(r9).data[0].marker.pattern.shape == "/"  # physical


def test_fingerprint_lights_the_cross_checks_that_involve_the_liar():
    _, res = _result("run04")
    fig = charts.fingerprint_figure(res, res.incidents[0])
    rows = list(fig.data[0].y)
    zs = np.asarray(fig.data[0].z, dtype=float)
    inside = [
        (t >= res.incidents[0].t_start) & (t <= res.incidents[0].t_end) for t in fig.data[0].x
    ]
    lit = {rows[i] for i in range(len(rows)) if np.nanmax(zs[i][inside]) > 1}
    assert {"front vs rear", "front vs gps"} <= lit  # the front wheel is in both
    assert "rear vs gps" not in lit  # the other two agree


def test_dossier_has_strip_and_fingerprint():
    df, res = _result("run04")
    html = dossier_html(df, res)
    assert "Which cross-checks fired" in html and 'aria-label="Incident timeline"' in html


def test_app_replay_slider_runs_for_every_scenario():
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    for opt in at.selectbox[0].options:
        at.selectbox[0].select(opt).run()
        assert not at.exception, opt
        assert at.slider, opt  # every scenario here has an incident to replay
        at.slider[0].set_value(at.slider[0].max).run()
        assert not at.exception, opt


@pytest.mark.parametrize("name", ["run04", "run09"])
def test_residual_trace_size_stays_small(name):
    _, res = _result(name)
    assert len(json.dumps(res.residual_trace)) < 40_000  # about 23 KB for a 120 s bike run
