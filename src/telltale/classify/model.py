"""Gradient-boosted classifier: family (sensor vs physical), then kind within the family.

The kind level is one binary GBT per label (one-vs-rest) because SHAP's TreeExplainer supports
sklearn's GradientBoostingClassifier only for binary targets. Probabilities are renormalised over
the labels of the predicted family. They are model scores, not calibrated confidences.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

FAMILIES = ("sensor", "physical")


@dataclass
class Prediction:
    family: str
    kind: str
    confidence: float
    shap: dict[str, float] = field(default_factory=dict)


def _gbt(params: dict, seed: int) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(**params, random_state=seed)


@dataclass
class Bundle:
    features: list[str]
    family_clf: GradientBoostingClassifier  # P(physical)
    kind_clfs: dict[str, dict[str, GradientBoostingClassifier]]  # family -> label -> binary GBT
    conformal: dict = field(default_factory=dict)  # filled by uncertainty.calibrate (M4 step 3)

    @classmethod
    def fit(
        cls, X: pd.DataFrame, family: pd.Series, kind: pd.Series, params: dict, seed: int
    ) -> Bundle:
        fam = _gbt(params, seed).fit(X, (family == "physical").astype(int))
        kinds: dict[str, dict[str, GradientBoostingClassifier]] = {}
        for f in FAMILIES:
            sub = family == f
            kinds[f] = {}
            for label in sorted(set(kind[sub])):
                y = (kind[sub] == label).astype(int)
                if y.nunique() == 2:  # a label that is the only one in its family needs no model
                    kinds[f][label] = _gbt(params, seed).fit(X[sub], y)
            if len(kinds[f]) == 0:
                kinds[f][next(iter(set(kind[sub])), "unknown")] = None  # type: ignore[assignment]
        return cls(list(X.columns), fam, kinds)

    def _row(self, feats: dict[str, float]) -> pd.DataFrame:
        return pd.DataFrame([[feats.get(f, 0.0) for f in self.features]], columns=self.features)

    def predict(self, feats: dict[str, float], top_k: int = 6, explain: bool = True) -> Prediction:
        x = self._row(feats)
        p_phys = float(self.family_clf.predict_proba(x)[0, 1])
        family = "physical" if p_phys >= 0.5 else "sensor"
        models = self.kind_clfs[family]
        scores = {
            lab: (float(m.predict_proba(x)[0, 1]) if m is not None else 1.0)
            for lab, m in models.items()
        }
        kind = max(scores, key=scores.get)
        p_kind = scores[kind] / max(sum(scores.values()), 1e-9)
        p_family = p_phys if family == "physical" else 1.0 - p_phys
        sv: dict[str, float] = {}
        if explain and models[kind] is not None:
            import shap  # lazy: the app and rule-only runs never import it

            vals = np.ravel(shap.TreeExplainer(models[kind]).shap_values(x))
            top = np.argsort(-np.abs(vals))[:top_k]
            sv = {self.features[i]: round(float(vals[i]), 3) for i in top}
        return Prediction(family, kind, round(p_family * p_kind, 3), sv)
