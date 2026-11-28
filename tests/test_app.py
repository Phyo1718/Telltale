import json
import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from telltale import engine, io
from telltale.report.site import build_site
from telltale.schema import AnalysisResult

ROOT = Path(__file__).resolve().parents[1]


def test_result_round_trip(tmp_path):
    df, meta = io.load_run(ROOT / "data/samples/run09.parquet")
    res = engine.analyze(df, meta, io.load_config(ROOT / "config/bike_sensors.yaml"), None)
    io.save_result(df, res, tmp_path)
    back = io.load_result(tmp_path / f"{meta.id}.result.json")
    assert back == res
    assert json.loads(json.dumps(back.to_dict())) == res.to_dict()
    assert isinstance(back, AnalysisResult)


def test_app_data_is_current(tmp_path):
    """Committed app/data must equal what the engine produces now (rebuild with make report)."""
    build_site(
        ROOT / "data/samples",
        tmp_path / "site",
        ROOT / "config/bike_sensors.yaml",
        ROOT / "config/car_comma.yaml",
        ROOT / "models/classifier.joblib",
        None,
        tmp_path / "app",
    )

    # Verdicts and windows only: SHAP/band floats can differ in the last digits across platforms.
    def key(path):
        res = json.loads(path.read_text())
        return [
            (i["family"], i["kind"], i["channel"], round(i["t_start"], 2), round(i["t_end"], 2))
            for i in res["incidents"]
        ]

    files = sorted(tmp_path.glob("app/*.result.json"))
    assert files
    for p in files:
        assert key(p) == key(ROOT / "app/data" / p.name), p.name


def test_app_runs_every_scenario():
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    for opt in at.selectbox[0].options:
        at.selectbox[0].select(opt).run()
        assert not at.exception, opt


def test_app_does_not_import_ml_stack():
    code = (
        "import sys; from streamlit.testing.v1 import AppTest;"
        f"AppTest.from_file('{ROOT / 'app/streamlit_app.py'}', default_timeout=30).run();"
        "bad=[m for m in ('shap','sklearn') if m in sys.modules]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
