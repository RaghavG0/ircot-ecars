from __future__ import annotations

from ircot_ecars.datasets.schemas import QAExample
from ircot_ecars.pipeline.baseline_rag import BaselineRAGPipeline
from ircot_ecars.pipeline.evidence import EvidencePool, is_near_duplicate
from ircot_ecars.pipeline.ircot import IRCoTPipeline
from ircot_ecars.pipeline.stopping import CoTExitPolicy, Decision
from ircot_ecars.reasoning.llm_client import LLMTimeoutError, ScriptedLLM
from ircot_ecars.reasoning.prompts import PromptBuilder
from ircot_ecars.reasoning.reasoning_step import AnswerGenerator, ReasoningStepGenerator
from ircot_ecars.retrieval.base import RetrievedDoc
from ircot_ecars.retrieval.bm25 import BM25Retriever
from ircot_ecars.utils.config import IRCoTConfig

from .conftest import make_para


def _pipeline(corpus, outputs, **cfg):
    llm = ScriptedLLM(outputs, context_window=100_000)
    builder = PromptBuilder("hotpotqa", "flan_t5", 2, 1, "direct")
    config = IRCoTConfig(**{"k": 2, **cfg})
    pipe = IRCoTPipeline(BM25Retriever.build(corpus), ReasoningStepGenerator(llm, builder),
                         AnswerGenerator(llm, builder), config)
    return pipe, llm


EXAMPLE = QAExample("q1", "Which country is the Eiffel Tower in?", ["France"], ["Eiffel Tower", "France"])


# ----------------------------------------------------------------- evidence pool
def test_pool_dedup_long_and_cap():
    pool = EvidencePool(max_paragraphs=2, skip_paragraph_words=5)
    a, b, c = make_para("A", "one two"), make_para("B", "three four"), make_para("C", "five")
    long_para = make_para("L", "w " * 10)
    near_dup = make_para("A", "one two!")
    added, skipped = pool.add([a, a, long_para, near_dup, b, c])
    assert added == [a, b]
    assert skipped == {"duplicate": 2, "too_long": 1, "pool_full": 1}
    long_a = make_para("Eiffel Tower", "The tower is in Paris, France.")
    assert is_near_duplicate([long_a], make_para("Eiffel Tower ", "The tower is in Paris, France!")) is True
    assert is_near_duplicate([long_a], make_para("Rhine", "A river in Germany.")) is False


# ----------------------------------------------------------------- IRCoT loop
def test_ircot_interleaves_and_stops_on_answer(toy_corpus):
    pipe, llm = _pipeline(toy_corpus, [
        "The Eiffel Tower is in Paris.",          # reason 1
        "Paris is the capital of France.",        # reason 2
        "So the answer is: France.",              # reason 3 -> exit
        "France",                                 # reader
    ])
    state = pipe.run(EXAMPLE)
    assert state.final_answer == "France"
    assert state.stop_decision == "STOP" and state.stop_reason == "cot_answered"
    assert state.reasoning_steps[-1] == "So the answer is: France."
    assert state.cot_answer == "France"
    # Query 0 is the question, then one query per non-final CoT sentence; wh-words are removed from all
    # BM25 queries, as in the official code.
    assert state.queries == ["country the Eiffel Tower in?", "The Eiffel Tower in Paris.",
                             "Paris the capital of France."]
    assert state.retrieval_calls == 3 and state.iteration == 2
    assert [p for _, p in llm.prompts][-1].suffix.startswith("Wikipedia Title:")  # reader sees the pool
    assert state.usage.total().calls == 4
    assert set(state.usage.by_purpose) == {"reason", "read"}


def test_ircot_max_reasoning_steps(toy_corpus):
    pipe, _ = _pipeline(toy_corpus, ["Paris is in France."] * 3 + ["France"], max_reasoning_steps=3)
    state = pipe.run(EXAMPLE)
    assert state.stop_decision == "BUDGET_EXHAUSTED" and state.stop_reason == "max_reasoning_steps"
    assert len(state.reasoning_steps) == 3 and state.final_answer == "France"


def test_ircot_empty_sentence_stops(toy_corpus):
    pipe, _ = _pipeline(toy_corpus, ["", "France"])
    state = pipe.run(EXAMPLE)
    assert state.stop_reason == "empty_sentence" and state.retrieval_calls == 1


def test_ircot_fixed_retrieval_budget(toy_corpus):
    pipe, _ = _pipeline(toy_corpus, ["Paris is in France.", "France"], max_retrieval_calls=2)
    state = pipe.run(EXAMPLE)
    assert state.retrieval_calls == 2 and state.stop_reason == "fixed_retrieval_budget"


def test_ircot_reasoning_timeout_still_answers(toy_corpus):
    pipe, _ = _pipeline(toy_corpus, [LLMTimeoutError("slow"), "France"])
    state = pipe.run(EXAMPLE)
    assert state.stop_reason == "llm_error" and state.final_answer == "France"
    assert any("reasoning_error" in e for e in state.errors)
    assert state.usage.by_purpose["reason"].errors == 1


def test_ircot_reader_failure_gives_empty_answer(toy_corpus):
    pipe, _ = _pipeline(toy_corpus, ["So the answer is: France.", LLMTimeoutError("slow")])
    state = pipe.run(EXAMPLE)
    assert state.final_answer == "" and any("reader_error" in e for e in state.errors)


class _EmptyRetriever:
    name = "empty"

    def retrieve(self, query, k):
        return []


class _BrokenRetriever:
    name = "broken"

    def retrieve(self, query, k):
        raise OSError("index file missing")


def test_ircot_with_empty_and_failing_retrieval():
    builder = PromptBuilder("hotpotqa", "flan_t5", 2, 1, "direct")
    for retriever in (_EmptyRetriever(), _BrokenRetriever()):
        llm = ScriptedLLM(["Paris is in France.", "So the answer is: France.", "France"], context_window=100_000)
        pipe = IRCoTPipeline(retriever, ReasoningStepGenerator(llm, builder), AnswerGenerator(llm, builder),
                             IRCoTConfig(k=2))
        state = pipe.run(EXAMPLE)
        assert state.paragraphs == [] and state.final_answer == "France"
        assert any(t["event"] == "empty_retrieval" for t in state.trace)
    assert any("retrieval_error" in e for e in state.errors)


class _DuplicateRetriever:
    name = "dup"

    def __init__(self, para):
        self.para = para

    def retrieve(self, query, k):
        return [RetrievedDoc(self.para, 1.0, i, self.name) for i in range(k)]


def test_ircot_duplicate_documents_are_added_once():
    para = make_para("Paris", "Paris is in France.")
    builder = PromptBuilder("hotpotqa", "flan_t5", 2, 1, "direct")
    llm = ScriptedLLM(["Paris is in France.", "So the answer is: France.", "France"], context_window=100_000)
    pipe = IRCoTPipeline(_DuplicateRetriever(para), ReasoningStepGenerator(llm, builder),
                         AnswerGenerator(llm, builder), IRCoTConfig(k=3))
    state = pipe.run(EXAMPLE)
    assert [p.pid for p in state.paragraphs] == [para.pid]
    assert state.retrieved_docs_total == 6
    assert state.retrieval_events[1].skipped == {"duplicate": 3}


def test_cot_exit_policy_order_matches_official():
    policy = CoTExitPolicy(max_reasoning_steps=1)

    class Step:  # minimal stand-in for ReasoningStep
        def __init__(self, sentence, answer):
            self.sentence, self.answer = sentence, answer

        @property
        def is_empty(self):
            return not self.sentence

    class S:
        reasoning_steps = ["x"]

    assert policy.after_reasoning(S(), Step("So the answer is: a.", "a")).reason == "cot_answered"
    assert policy.after_reasoning(S(), Step("x", None)).decision is Decision.BUDGET_EXHAUSTED


def test_baseline_rag_single_retrieval(toy_corpus):
    llm = ScriptedLLM(["France"], context_window=100_000)
    builder = PromptBuilder("hotpotqa", "flan_t5", 2, 1, "direct")
    pipe = BaselineRAGPipeline(BM25Retriever.build(toy_corpus), AnswerGenerator(llm, builder), 3, IRCoTConfig())
    state = pipe.run(EXAMPLE)
    assert state.retrieval_calls == 1 and len(state.paragraphs) == 3 and state.final_answer == "France"
    record = state.to_record()
    assert record["llm_calls"] == 1 and record["retrieved_docs_total"] == 3 and record["latency_s"] >= 0
