"""Steps shared by every pipeline: one retrieval call into the pool, and the final reader call."""

from __future__ import annotations

import time

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.pipeline.evidence import EvidencePool
from ircot_ecars.pipeline.state import PipelineState, RetrievalEvent
from ircot_ecars.reasoning.llm_client import LLMError, LLMQuotaError
from ircot_ecars.reasoning.reasoning_step import AnswerGenerator
from ircot_ecars.retrieval.base import Retriever


def run_retrieval(state: PipelineState, retriever: Retriever, pool: EvidencePool, query: str, k: int) -> list[Paragraph]:
    """One retrieval call: retrieve, add to the pool, record the event. Returns added paragraphs."""
    start = time.perf_counter()
    try:
        hits = retriever.retrieve(query, k) if query.strip() else []
    except Exception as exc:  # a broken index must not crash a whole run
        state.errors.append(f"retrieval_error: {type(exc).__name__}: {exc}")
        hits = []
    added, skipped = pool.add(h.paragraph for h in hits)
    latency = time.perf_counter() - start
    state.retrieval_latency_s += latency
    state.queries.append(query)
    state.retrieval_events.append(RetrievalEvent(
        call_index=len(state.retrieval_events), query=query, retrieved_pids=[h.pid for h in hits],
        added_pids=[p.pid for p in added], skipped=skipped, latency_s=latency))
    state.paragraphs = list(pool.paragraphs)
    if not hits:
        state.log("empty_retrieval", query=query)
    return added


def run_reader(state: PipelineState, reader: AnswerGenerator) -> None:
    try:
        out = reader.answer(state.question, state.paragraphs)
    except LLMQuotaError:
        raise  # a used-up quota must end the run, not be recorded as an empty answer
    except LLMError as exc:
        state.errors.append(f"reader_error: {exc}")
        state.usage.add_error("read")
        state.final_answer = ""
        return
    state.record_llm(out.response)
    state.final_answer = out.answer
    state.reader_raw_output = out.raw_output
