import json
from pathlib import Path

import pytest
from scripts.update_readme import END, START, render_block, replace_block

ROOT = Path(__file__).resolve().parents[1]


def _bench():
    det = {
        "iou_min": 0.5,
        "precision": 0.9,
        "recall": 0.8,
        "recall_any_overlap": 0.95,
        "false_incidents_per_clean_run": 0.0,
    }
    cls = {"n": 10, "family_accuracy": 1.0, "sensor_channel_accuracy": 0.9, "kind_macro_f1": 0.8}
    m = {
        "n_runs": 60,
        "n_clean_runs": 15,
        "n_faults": 70,
        "detection": det,
        "classification_on_matched": cls,
    }
    cov = {"target": 0.9, "by_key": {"v_front": {"coverage": 0.9, "min_run_coverage": 0.8}}}
    return {"methods": {"rules": m, "gbt": m}, "coverage": cov}


def test_block_comes_only_from_the_json():
    b = render_block(_bench(), "abc1234")
    assert "abc1234" in b and "90.0%" in b and "0.80 (n=10)" in b and "| GBT |" in b
    assert "worst single run 80.0%" in b


def test_replace_is_idempotent_and_keeps_surroundings():
    readme = f"top\n{START}\nold\n{END}\nbottom\n"
    once = replace_block(readme, "NEW")
    assert once == f"top\n{START}\nNEW\n{END}\nbottom\n"
    assert replace_block(once, "NEW") == once


def test_missing_markers_fail_loudly():
    with pytest.raises(ValueError):
        replace_block("no markers", "x")


def test_real_bench_json_renders():
    p = ROOT / "site" / "benchmark.json"
    if p.exists():  # produced by make bench; absent on a fresh clone before the bench step
        assert "Detection" in render_block(json.loads(p.read_text()), "x")
