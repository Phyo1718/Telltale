import numpy as np
import pandas as pd
import pytest

from telltale import engine
from telltale.classify import features
from telltale.classify.model import Bundle
from telltale.io import load_config, load_model
from telltale.sim.scenarios import named_run

CFG = load_config("config/bike_sensors.yaml")


def _toy() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(0)
    n = 120
    a, b = rng.normal(size=n), rng.normal(size=n)
    family = pd.Series(np.where(a > 0, "physical", "sensor"))
    kind = pd.Series(
        np.where(
            a > 0, np.where(b > 0, "brake_fade", "load_change"), np.where(b > 0, "spike", "stuck")
        )
    )
    return pd.DataFrame({"a": a, "b": b}), family, kind


def test_bundle_learns_family_and_kind_and_explains():
    X, family, kind = _toy()
    m = Bundle.fit(X, family, kind, {"n_estimators": 30, "max_depth": 2}, seed=0)
    p = m.predict({"a": 2.0, "b": 2.0}, top_k=2)
    assert (p.family, p.kind) == ("physical", "brake_fade")
    assert 0.5 < p.confidence <= 1.0
    assert set(p.shap) <= {"a", "b"} and len(p.shap) == 2


def test_training_is_deterministic():
    X, family, kind = _toy()
    a = Bundle.fit(X, family, kind, {"n_estimators": 20}, seed=0).predict({"a": 0.3, "b": -0.2})
    b = Bundle.fit(X, family, kind, {"n_estimators": 20}, seed=0).predict({"a": 0.3, "b": -0.2})
    assert a == b


def test_feature_vector_matches_declared_names_and_is_finite():
    df, meta, _ = named_run("run04", CFG)
    c = engine.candidates(df, CFG)
    g = c.groups[0]
    f = features.extract(g, df, c.zf, c.trace, CFG, "v_front")
    assert list(f) == features.feature_names(list(c.zf.columns))
    assert np.isfinite(list(f.values())).all()
    assert f["zero_run_s"] >= 0.5  # the dropout


@pytest.mark.parametrize(
    "run, family, kind", [("run04", "sensor", "dropout"), ("run09", "physical", "brake_fade")]
)
def test_committed_model_on_story_runs(run, family, kind):
    df, meta, _ = named_run(run, CFG)
    inc = engine.analyze(df, meta, CFG, model=load_model("models/classifier.joblib")).incidents
    assert [(i.family, i.kind) for i in inc] == [(family, kind)]
    assert 0.0 < inc[0].confidence <= 1.0
    assert inc[0].shap and inc[0].evidence["rule_verdict"]
