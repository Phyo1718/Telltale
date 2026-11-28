import pytest

from telltale import benchmark as B
from telltale.schema import AnalysisResult, Incident, InjectedFault, RunMeta

META = RunMeta(id="t", title="t", source="synthetic", seed=0)


def _inc(i, t0, t1, family="sensor", kind="dropout", channel="v_front"):
    return Incident(i, t0, t1, channel, family, kind, None, "rule")


def _res(*incidents):
    return AnalysisResult(meta=META, incidents=list(incidents), residual_summary={})


def test_iou():
    assert B.iou(0, 2, 1, 3) == pytest.approx(1 / 3)
    assert B.iou(0, 1, 2, 3) == 0.0


def test_match_is_one_to_one_and_needs_half_overlap():
    faults = [InjectedFault("dropout", "sensor", "v_front", 10.0, 14.0)]
    two = _res(_inc(1, 10.0, 14.0), _inc(2, 10.5, 14.5))
    assert B.match(two, faults) == [(0, 0)]  # the better one wins, the other is a false positive
    assert B.match(_res(_inc(1, 13.0, 20.0)), faults) == []


def test_evaluate_counts_and_hard_negative_label():
    f_ok = InjectedFault("drift", "sensor", "p_brake", 10.0, 14.0, {"hard_negative": True})
    f_miss = InjectedFault("spike", "sensor", "v_rear", 30.0, 34.0)
    res = _res(_inc(1, 10.1, 14.2, kind="drift", channel="p_brake"), _inc(2, 50.0, 52.0))
    rep = B.evaluate([(res, [f_ok, f_miss]), (_res(), [])])
    d = rep["detection"]
    assert (d["precision"], d["recall"]) == (0.5, 0.5)
    assert d["false_incidents_per_clean_run"] == 0.0
    assert rep["classification_on_matched"]["confusion"]["pressure_drift"]["pressure_drift"] == 1


def test_macro_f1():
    f1, per = B.macro_f1(["a", "a", "b"], ["a", "b", "b"])
    assert per == {"a": pytest.approx(2 / 3), "b": pytest.approx(2 / 3)}
    assert f1 == pytest.approx(2 / 3)
