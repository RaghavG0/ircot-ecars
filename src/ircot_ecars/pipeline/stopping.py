"""Stopping policies for the IRCoT loop.

The loop asks its policy for a decision after every retrieval call and after
every reasoning step. Keeping the policy separate from the loop means the
original IRCoT rule, the fixed-budget control and ECARS run through the *same*
loop code and differ only in when they stop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ircot_ecars.datasets.schemas import Paragraph
    from ircot_ecars.pipeline.state import PipelineState
    from ircot_ecars.reasoning.reasoning_step import ReasoningStep


class Decision(str, Enum):
    CONTINUE = "CONTINUE"
    STOP = "STOP"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


@dataclass(frozen=True)
class PolicyDecision:
    decision: Decision
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def should_stop(self) -> bool:
        return self.decision is not Decision.CONTINUE


CONTINUE = PolicyDecision(Decision.CONTINUE)


class StoppingPolicy(Protocol):
    name: str

    def start(self, state: PipelineState) -> None: ...

    def after_retrieval(self, state: PipelineState, added: list[Paragraph]) -> PolicyDecision: ...

    def after_reasoning(self, state: PipelineState, step: ReasoningStep) -> PolicyDecision: ...

    def wants_reasoning(self, state: PipelineState) -> bool:
        """False to skip the reason step this round (used by the ECARS override ablation)."""
        ...

    def choose_query(self, state: PipelineState, default_query: str) -> str | None:
        """Return the query to run next, or None to skip retrieval this round."""
        ...


class CoTExitPolicy:
    """The original IRCoT rule (paper §3.1, official exit controller).

    Stop when the newest CoT sentence contains "answer is:", when it is empty,
    or when ``max_reasoning_steps`` sentences exist. ``max_retrieval_calls``
    adds the fixed-iteration control used in the ECARS experiments (None
    reproduces IRCoT unchanged).
    """

    name = "ircot"

    def __init__(self, max_reasoning_steps: int = 8, max_retrieval_calls: int | None = None) -> None:
        self.max_reasoning_steps = max_reasoning_steps
        self.max_retrieval_calls = max_retrieval_calls
        if max_retrieval_calls is not None:
            self.name = f"ircot_fixed{max_retrieval_calls}"

    def start(self, state: PipelineState) -> None:
        return None

    def after_retrieval(self, state: PipelineState, added: list[Paragraph]) -> PolicyDecision:
        if self.max_retrieval_calls is not None and state.retrieval_calls >= self.max_retrieval_calls:
            return PolicyDecision(Decision.BUDGET_EXHAUSTED, "fixed_retrieval_budget")
        return CONTINUE

    def after_reasoning(self, state: PipelineState, step: ReasoningStep) -> PolicyDecision:
        if step.is_empty:
            return PolicyDecision(Decision.STOP, "empty_sentence")
        if step.answer is not None:
            return PolicyDecision(Decision.STOP, "cot_answered", {"cot_answer": step.answer})
        if len(state.reasoning_steps) >= self.max_reasoning_steps:
            return PolicyDecision(Decision.BUDGET_EXHAUSTED, "max_reasoning_steps")
        return CONTINUE

    def wants_reasoning(self, state: PipelineState) -> bool:
        return True

    def choose_query(self, state: PipelineState, default_query: str) -> str | None:
        return default_query
