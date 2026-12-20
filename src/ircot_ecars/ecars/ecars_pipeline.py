"""IRCoT + ECARS.

ECARS is implemented as a :class:`~ircot_ecars.pipeline.stopping.StoppingPolicy`
plugged into the unchanged IRCoT loop:

* ``start`` – extract the question's information requirements.
* ``after_retrieval`` – update the evidence tracker with the pool, compute
  coverage and let the :class:`StoppingController` decide.
* ``after_reasoning`` – keep IRCoT's own exits ("answer is:", empty sentence,
  step cap). With ``override_cot_exit`` (an ablation, off by default) a CoT
  that has answered while coverage is below the threshold does not stop the
  loop; ECARS then retrieves with the text of unsupported requirements.
* ``choose_query`` – skip queries that were already issued (repeated-query
  handling), substituting an unused open-requirement query when possible.

All LLM calls ECARS adds (``decompose``, ``judge``) are recorded in the state's
usage ledger and count towards its cost.
"""

from __future__ import annotations

from typing import Any

from ircot_ecars.datasets.schemas import Paragraph, QAExample
from ircot_ecars.ecars.coverage_estimator import CoverageEstimator, CoverageReport
from ircot_ecars.ecars.evidence_tracker import EvidenceTracker
from ircot_ecars.ecars.requirements import RequirementExtractor, RequirementSet
from ircot_ecars.ecars.stopping_controller import StoppingController
from ircot_ecars.ecars.support_judge import SupportJudge
from ircot_ecars.pipeline.state import PipelineState
from ircot_ecars.pipeline.stopping import CONTINUE, Decision, PolicyDecision
from ircot_ecars.reasoning.reasoning_step import ReasoningStep
from ircot_ecars.utils.config import ECARSConfig


def normalise_query(query: str) -> str:
    return " ".join(query.lower().split())


class ECARSPolicy:
    name = "ecars"

    def __init__(self, extractor: RequirementExtractor, judge: SupportJudge, config: ECARSConfig,
                 max_reasoning_steps: int) -> None:
        self.extractor = extractor
        self.judge = judge
        self.config = config
        self.max_reasoning_steps = max_reasoning_steps
        self.estimator = CoverageEstimator(config.coverage.aggregation)
        self.controller = StoppingController(
            threshold=config.coverage.threshold,
            # Same budget as IRCoT: the initial retrieval plus one per reasoning step.
            max_retrieval_calls=max_reasoning_steps + 1,
            min_retrieval_calls=config.controller.min_retrieval_calls,
            patience=config.controller.patience,
        )
        self.tracker: EvidenceTracker | None = None
        self.requirement_set: RequirementSet | None = None
        self.last_coverage: CoverageReport | None = None
        self.cot_finished = False
        self.coverage_trace: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ hooks
    def start(self, state: PipelineState) -> None:
        self.requirement_set = self.extractor.extract(state.question)
        if self.requirement_set.response is not None:
            state.record_llm(self.requirement_set.response)
        if self.requirement_set.error:
            state.errors.append(f"requirements_{self.requirement_set.error}")
            if self.requirement_set.error.startswith("llm_error"):
                state.usage.add_error("decompose")
        self.tracker = EvidenceTracker(self.requirement_set.requirements, self.judge, self.config.support_threshold,
                                       self.config.judge_top_n)
        state.log("requirements", **self.requirement_set.to_dict())

    def after_retrieval(self, state: PipelineState, added: list[Paragraph]) -> PolicyDecision:
        assert self.tracker is not None, "start() must be called first"
        update = self.tracker.update(state.paragraphs, retrieval_call=max(state.retrieval_calls - 1, 0))
        for verdict in update.verdicts:
            if verdict.response is not None:
                state.record_llm(verdict.response)
            elif verdict.error and verdict.error.startswith("llm_error"):
                state.usage.add_error("judge")
        coverage = self.estimator.compute(self.tracker)
        self.last_coverage = coverage
        decision = self.controller.decide(coverage, state.retrieval_calls, update.found_meaningful_evidence)
        entry = {"retrieval_calls": state.retrieval_calls, "added": len(added), "judge_calls": update.judge_calls,
                 "newly_supported": update.newly_supported, **coverage.to_dict(), "decision": decision.decision.value,
                 "reason": decision.reason}
        self.coverage_trace.append(entry)
        state.log("coverage", **entry)
        self._export(state)
        return decision

    def after_reasoning(self, state: PipelineState, step: ReasoningStep) -> PolicyDecision:
        # Same order of checks as the IRCoT exit controller.
        cot_exit = "empty_sentence" if step.is_empty else ("cot_answered" if step.answer is not None else None)
        if cot_exit is None:
            if len(state.reasoning_steps) >= self.max_reasoning_steps:
                return PolicyDecision(Decision.BUDGET_EXHAUSTED, "max_reasoning_steps")
            return CONTINUE
        coverage_low = self.last_coverage is None or self.last_coverage.score < self.config.coverage.threshold
        if self.config.override_cot_exit and coverage_low and self._unused_requirement_query(state) is not None:
            self.cot_finished = True
            state.log("cot_exit_overridden", reason=cot_exit)
            return CONTINUE
        return PolicyDecision(Decision.STOP, cot_exit)

    def wants_reasoning(self, state: PipelineState) -> bool:
        return not self.cot_finished

    def choose_query(self, state: PipelineState, default_query: str) -> str | None:
        issued = {normalise_query(q) for q in state.queries}
        if self.cot_finished:
            query = self._unused_requirement_query(state)
            if query is None:
                state.log("no_query_left")
            return query
        if self.config.skip_repeated_queries and normalise_query(default_query) in issued:
            substitute = self._unused_requirement_query(state)
            state.log("repeated_query", query=default_query, substitute=substitute)
            return substitute
        return default_query

    # ------------------------------------------------------------------ helpers
    def _unused_requirement_query(self, state: PipelineState) -> str | None:
        assert self.tracker is not None
        issued = {normalise_query(q) for q in state.queries}
        for _rid, text in self.tracker.open_requirements():
            if normalise_query(text) not in issued:
                return text
        return None

    def _export(self, state: PipelineState) -> None:
        assert self.tracker is not None and self.requirement_set is not None
        state.extra["ecars"] = {
            "requirements": self.requirement_set.to_dict(),
            "evidence": self.tracker.to_dict(),
            "coverage_trace": self.coverage_trace,
            "final_coverage": self.last_coverage.to_dict() if self.last_coverage else None,
        }


def ecars_policy_factory(extractor: RequirementExtractor, judge: SupportJudge, config: ECARSConfig,
                         max_reasoning_steps: int):
    """Factory for :class:`~ircot_ecars.pipeline.ircot.IRCoTPipeline` (a fresh policy per question)."""

    def factory(_example: QAExample) -> ECARSPolicy:
        return ECARSPolicy(extractor, judge, config, max_reasoning_steps)

    return factory
