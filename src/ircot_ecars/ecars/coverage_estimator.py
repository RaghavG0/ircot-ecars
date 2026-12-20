"""Aggregate requirement-level support into one coverage score in [0, 1].

* ``fraction``  – share of requirements marked supported (default).
* ``soft_mean`` – mean of each requirement's best support score.
* ``min``       – the weakest requirement's best support score (all hops needed).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ircot_ecars.ecars.evidence_tracker import EvidenceTracker


@dataclass(frozen=True)
class CoverageReport:
    score: float
    aggregation: str
    n_requirements: int
    n_supported: int
    per_requirement: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {"score": round(self.score, 4), "aggregation": self.aggregation, "n_requirements": self.n_requirements,
                "n_supported": self.n_supported, "per_requirement": self.per_requirement}


class CoverageEstimator:
    def __init__(self, aggregation: Literal["fraction", "soft_mean", "min"] = "fraction") -> None:
        if aggregation not in ("fraction", "soft_mean", "min"):
            raise ValueError(f"Unknown coverage aggregation: {aggregation}")
        self.aggregation = aggregation

    def compute(self, tracker: EvidenceTracker) -> CoverageReport:
        statuses = [tracker.statuses[r] for r in tracker.order]
        scores = {s.requirement.rid: s.support_score for s in statuses}
        supported = sum(1 for s in statuses if s.supported)
        if self.aggregation == "fraction":
            value = supported / len(statuses)
        elif self.aggregation == "soft_mean":
            value = sum(scores.values()) / len(scores)
        else:
            value = min(scores.values())
        return CoverageReport(value, self.aggregation, len(statuses), supported, scores)
