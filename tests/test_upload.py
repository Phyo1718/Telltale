import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from telltale import engine, io
from telltale.upload import MAX_BYTES, UploadError, analyze_upload

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data/samples"
PAGE = str(ROOT / "app/pages/2_Your_data.py")


def key(result):
    return [
        (i.family, i.kind, i.channel, i.t_start, i.t_end, i.rule_violated) for i in result.incidents
    ]


def cli_rules(name, config):
    df, meta = io.load_run(SAMPLES / f"{name}.parquet")
    return engine.analyze(df, meta, io.load_config(ROOT / "config" / config), None)


def test_upload_equals_cli_rules_path_bike():
    cli = cli_rules("run04", "bike_sensors.yaml")
    assert cli.incidents
    _, up = analyze_upload("run04.parquet", (SAMPLES / "run04.parquet").read_bytes(), "bike")
    assert key(up) == key(cli)
    assert up.residual_trace == cli.residual_trace
    assert up.meta.source == "uploaded"


def test_upload_equals_cli_rules_path_car_and_csv():
    cli = cli_rules("run_comma", "car_comma.yaml")
    df = pd.read_parquet(SAMPLES / "run_comma.parquet")
    _, up = analyze_upload("drive.csv", df.to_csv(index=False).encode(), "car")
    assert key(up) == key(cli)


def test_extra_columns_are_ignored():
    df = pd.read_parquet(SAMPLES / "run04.parquet").assign(note=1.0)
    out, _ = analyze_upload("x.csv", df.to_csv(index=False).encode(), "bike")
    assert "note" not in out.columns


def good() -> pd.DataFrame:
    return pd.read_parquet(SAMPLES / "run04.parquet")


def csv(df) -> bytes:
    return df.to_csv(index=False).encode()


@pytest.mark.parametrize(
    ("name", "data", "layout", "words"),
    [
        ("big.csv", b"x" * (MAX_BYTES + 1), "bike", "limit"),
        ("run.txt", b"t,v\n", "bike", ".csv or .parquet"),
        ("bad.parquet", b"not a parquet file", "bike", "Could not read"),
        ("bad.csv", b"\x00\x01\x02", "bike", "Missing column"),
        ("run.csv", csv(good().drop(columns=["p_brake", "T_disc"])), "bike", "p_brake"),
        ("run.csv", csv(good().assign(v_gps="fast")), "bike", "numeric"),
        ("run.csv", csv(good().head(100)), "bike", "rows"),
        ("run.csv", csv(good().assign(v_front=np.nan)), "bike", "v_front"),
        (
            "run.csv",
            csv(good().assign(t=lambda d: d.t.iloc[::-1].to_numpy())),
            "bike",
            "increasing",
        ),
        ("run.csv", csv(good().assign(t=lambda d: d.t * 5)), "bike", "Resample"),
        ("run.csv", csv(good()), "tractor", "layout"),
    ],
)
def test_bad_files_give_readable_errors(name, data, layout, words):
    with pytest.raises(UploadError, match=words):
        analyze_upload(name, data, layout)


def test_upload_path_imports_no_ml_stack():
    code = (
        "import sys; from telltale.upload import analyze_upload;"
        f"analyze_upload('r.parquet', open('{SAMPLES / 'run04.parquet'}','rb').read(), 'bike');"
        "bad=[m for m in ('shap','sklearn') if m in sys.modules]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_page_sample_flow_and_privacy_copy():
    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Nothing is stored" in text
    at.button[0].click().run()
    assert not at.exception
    assert any("source: uploaded" in m.value for m in at.markdown)


def test_page_does_not_import_ml_stack():
    code = (
        "import sys; from streamlit.testing.v1 import AppTest;"
        f"at=AppTest.from_file('{PAGE}', default_timeout=60).run(); at.button[0].click().run();"
        "assert not at.exception;"
        "bad=[m for m in ('shap','sklearn') if m in sys.modules]; assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)
