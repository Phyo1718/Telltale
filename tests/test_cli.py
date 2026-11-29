import json
import re
import subprocess
import sys

import pandas as pd
from scripts.generate_dataset import make_run

from telltale import engine, io
from telltale.io import save_run
from telltale.schema import SCHEMA_VERSION


def test_golden_end_to_end(tmp_path):
    df, meta, faults = make_run()
    res = engine.analyze(df, meta, io.load_config("config/bike_sensors.yaml")).to_dict()
    assert res["version"] == SCHEMA_VERSION == 4
    assert json.loads(json.dumps(res)) == res  # JSON-serialisable
    assert [(i["kind"], i["channel"]) for i in res["incidents"]] == [("dropout", "v_front")]
    assert abs(res["incidents"][0]["t_start"] - faults[0].t_start) < 0.5  # smoothing pads edges


def test_cli_writes_offline_report(tmp_path):
    df, meta, faults = make_run()
    run = tmp_path / "run.parquet"
    save_run(df, meta, faults, run)
    out = tmp_path / "report.html"
    p = subprocess.run(
        [sys.executable, "-m", "telltale.cli", "analyze", str(run), "--out", str(out), "--no-open"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "1 incident" in p.stdout
    html = out.read_text()
    assert "source: synthetic" in html
    # Offline rule. plotly.js inlines attribution URLs as string data, so check the markup
    # outside <script> bodies and forbid any external script/link tag.
    markup = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.S)
    assert "http" not in markup
    assert not re.search(r"<script[^>]+src=", html)
    assert "<link" not in html
    assert isinstance(pd.read_parquet(run), pd.DataFrame)
