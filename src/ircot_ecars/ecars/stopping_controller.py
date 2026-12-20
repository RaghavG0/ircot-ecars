"""The ECARS stopping decision, evaluated after every retrieval call.

Order of checks:

1. ``STOP`` (coverage_reached) – coverage >= threshold and at least
   ``min_retrieval_calls`` calls were made.
2. ``BUDGET_EXHAUSTED`` – the retrieval budget is used up.
3. ``STOP`` (no_progress) – ``patience`` consecutive rounds found no meaningful
   new evidence (no new supported requirement, no partial support, no coverage gain).
4. ``CONTINUE`` otherwise.

The final answer's correctness is never an input; only evidence is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ircot_ecars.ecars.coverage_estimator import CoverageReport
from ircot_ecars.pipeline.stopping import CONTINUE, Decision, PolicyDecision


@dataclass
class StoppingController:
    threshold: float = 1.0
    max_retrieval_calls: int = 9
    min_retrieval_calls: int = 1
    patience: int = 2
    stalled_rounds: int = 0
    history: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("coverage threshold must be in [0, 1]")
        if self.max_retrieval_calls < 1 or self.min_retrieval_calls < 1 or self.patience < 1:
            raise ValueError("max_retrieval_calls, min_retrieval_calls and patience must be >= 1")

    def decide(self, coverage: CoverageReport, retrieval_calls: int, meaningful_new_evidence: bool) -> PolicyDecision:
        previous = self.history[-1] if self.history else 0.0
        self.history.append(coverage.score)
        gained = coverage.score > previous + 1e-9
        self.stalled_rounds = 0 if (meaningful_new_evidence or gained) else self.stalled_rounds + 1
        details = {"coverage": round(coverage.score, 4), "retrieval_calls": retrieval_calls,
                   "stalled_rounds": self.stalled_rounds}
        if coverage.score >= self.threshold and retrieval_calls >= self.min_retrieval_calls:
            return PolicyDecision(Decision.STOP, "coverage_reached", details)
        if retrieval_calls >= self.max_retrieval_calls:
            return PolicyDecision(Decision.BUDGET_EXHAUSTED, "retrieval_budget", details)
        if self.stalled_rounds >= self.patience:
            return PolicyDecision(Decision.STOP, "no_progress", details)
        return CONTINUE
