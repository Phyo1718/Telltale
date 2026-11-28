"""Result contract. Change on purpose, bump SCHEMA_VERSION, update the golden test."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

SCHEMA_VERSION = 2  # v2: Incident.evidence, AnalysisResult.regime_trace


@dataclass
class RunMeta:
    id: str
    title: str
    source: Literal["synthetic", "real"]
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


@dataclass
class AnalysisResult:
    meta: RunMeta
    incidents: list[Incident]
    residual_summary: dict
    regime_trace: list[dict] = field(default_factory=list)
    version: int = SCHEMA_VERSION

    def to_dict(self) -> dict:
        return asdict(self)
