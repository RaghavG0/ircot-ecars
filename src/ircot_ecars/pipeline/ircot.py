"""IRCoT: interleaving retrieval with chain-of-thought reasoning (Trivedi et al., ACL 2023).

Loop (paper §3.1; official ``ircot_qa_*`` configs)::

    pool  <- retrieve(question, K)                         # retrieval call 0
    while policy says CONTINUE:
        s <- first sentence of LLM(demos, pool, question, CoT)   # reason
        if policy stops after s:  break                     # "answer is:", empty, step cap
        q <- last non-reasoning CoT sentence, wh-words removed
        pool <- pool + retrieve(q, K)  (dedup, <= 15 paragraphs)  # retrieve
    answer <- Reader(demos, pool, question)                 # separate QA reader

The stopping rule is a pluggable :class:`~ircot_ecars.pipeline.stopping.StoppingPolicy`;
:class:`~ircot_ecars.pipeline.stopping.CoTExitPolicy` reproduces the paper.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from ircot_ecars.datasets.schemas import QAExample
from ircot_ecars.pipeline.evidence import EvidencePool
from ircot_ecars.pipeline.state import PipelineState
from ircot_ecars.pipeline.steps import run_reader, run_retrieval
from ircot_ecars.pipeline.stopping import CoTExitPolicy, Decision, PolicyDecision, StoppingPolicy
from ircot_ecars.reasoning.llm_client import LLMError, LLMQuotaError
from ircot_ecars.reasoning.reasoning_step import (
    AnswerGenerator,
    QueryGenerator,
    ReasoningStepGenerator,
    remove_wh_words,
)
from ircot_ecars.retrieval.base import Retriever
from ircot_ecars.utils.config import IRCoTConfig
from ircot_ecars.utils.logging import get_logger

logger = get_logger(__name__)

PolicyFactory = Callable[[QAExample], StoppingPolicy]


class IRCoTPipeline:
    """Runs the IRCoT loop for one question at a time."""

    def __init__(self, retriever: Retriever, reasoner: ReasoningStepGenerator, reader: AnswerGenerator,
                 config: IRCoTConfig, policy_factory: PolicyFactory | None = None,
                 query_generator: QueryGenerator | None = None, system_name: str | None = None) -> None:
        self.retriever = retriever
        self.reasoner = reasoner
        self.reader = reader
        self.config = config
        self.query_generator = query_generator or QueryGenerator(config.filter_reasoning_sentences,
                                                                 config.remove_wh_words)
        self.policy_factory = policy_factory or (
            lambda _ex: CoTExitPolicy(config.max_reasoning_steps, config.max_retrieval_calls))
        self.system_name = system_name

    def _apply(self, state: PipelineState, decision: PolicyDecision) -> bool:
        if decision.should_stop:
            state.stop_decision = decision.decision.value
            state.stop_reason = decision.reason
            state.log("stop", decision=decision.decision.value, reason=decision.reason, **decision.details)
            return True
        return False

    def run(self, example: QAExample) -> PipelineState:
        policy = self.policy_factory(example)
        state = PipelineState(qid=example.qid, question=example.question, system=self.system_name or policy.name)
        pool = EvidencePool(self.config.max_paragraphs, self.config.skip_paragraph_words, self.config.dedup_threshold)
        start = time.perf_counter()
        policy.start(state)

        # Official code strips wh-words from every BM25 query, the question included.
        first_query = remove_wh_words(example.question) if self.config.remove_wh_words else example.question
        added = run_retrieval(state, self.retriever, pool, first_query, self.config.k)
        stopped = self._apply(state, policy.after_retrieval(state, added))
        while not stopped:
            # Hard safety cap, whatever the policy says: at most max_reasoning_steps rounds.
            if state.iteration >= self.config.max_reasoning_steps:
                self._apply(state, PolicyDecision(Decision.BUDGET_EXHAUSTED, "max_rounds"))
                break
            if policy.wants_reasoning(state):
                try:
                    step = self.reasoner.generate(state.question, state.paragraphs, state.reasoning_steps)
                except LLMQuotaError:
                    raise  # a used-up quota must end the run, not be recorded as an empty answer
                except LLMError as exc:
                    state.errors.append(f"reasoning_error: {exc}")
                    state.usage.add_error("reason")
                    self._apply(state, PolicyDecision(Decision.STOP, "llm_error"))
                    break
                state.record_llm(step.response)
                state.current_reasoning_step = step.sentence
                state.reasoning_steps.append(step.sentence)
                if step.answer is not None:
                    state.cot_answer = step.answer
                state.log("reason", sentence=step.sentence, raw=step.raw_output,
                          demos_dropped=step.prompt_demos_dropped)
                if self._apply(state, policy.after_reasoning(state, step)):
                    break
            default_query = self.query_generator.make_query(state.question, state.reasoning_steps)
            query = policy.choose_query(state, default_query)
            state.iteration += 1
            if query is None:
                state.log("query_skipped", default_query=default_query)
                added = []
            else:
                added = run_retrieval(state, self.retriever, pool, query, self.config.k)
            stopped = self._apply(state, policy.after_retrieval(state, added))

        run_reader(state, self.reader)
        state.latency_s = time.perf_counter() - start
        return state
