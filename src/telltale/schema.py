"""Result contract. Change on purpose, bump SCHEMA_VERSION, update the golden test."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

SCHEMA_VERSION = 4  # v4: residual_trace; v3: Incident.shap, .expected; v2: evidence, regime_trace


@dataclass
class RunMeta:
    id: str
    title: str
    source: Literal["synthetic", "real", "uploaded"]
    seed: int | None = None


@dataclass
class InjectedFault:
    kind: str
    family: Literal["sensor", "physical"]
    channel: str
    t_start: float
    t_end: float
    params: dict = field(default_factory=dict)


@dataclass
class Incident:
    id: int
    t_start: float
    t_end: float
    channel: str
    family: str
    kind: str
    confidence: float | None
    rule_violated: str
    evidence: dict = field(default_factory=dict)
    shap: dict = field(default_factory=dict)  # feature -> SHAP value (GBT only)
    expected: dict | None = None  # {channel, t[], mean[], lo[], hi[]} (GBT bundle only)


@dataclass
class AnalysisResult:
    meta: RunMeta
    incidents: list[Incident]
    residual_summary: dict
    regime_trace: list[dict] = field(default_factory=list)
    # {bin_s, t[], threshold{name}, z{name: [max |z| per bin]}}: max-pooled so a spike survives
    residual_trace: dict = field(default_factory=dict)
    version: int = SCHEMA_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> AnalysisResult:
        return cls(
            meta=RunMeta(**d["meta"]),
            incidents=[Incident(**i) for i in d["incidents"]],
            residual_summary=d["residual_summary"],
            regime_trace=d.get("regime_trace", []),
            residual_trace=d.get("residual_trace", {}),
            version=d["version"],
        )
