"""Explicit per-question state shared by every pipeline.

Everything a run decides or consumes is stored here, so a prediction file is a
complete audit trail: queries, retrieved and added paragraphs, CoT sentences,
stopping decisions, LLM usage per purpose, latencies and errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.reasoning.llm_client import LLMResponse, UsageLedger


@dataclass
class RetrievalEvent:
    call_index: int  # 0 = the initial retrieval with the question
    query: str
    retrieved_pids: list[str]
    added_pids: list[str]
    skipped: dict[str, int]
    latency_s: float

    def to_dict(self) -> dict[str, Any]:
        return {"call_index": self.call_index, "query": self.query, "retrieved_pids": self.retrieved_pids,
                "added_pids": self.added_pids, "skipped": self.skipped, "latency_s": round(self.latency_s, 6)}


@dataclass
class PipelineState:
    qid: str
    question: str
    system: str
    current_reasoning_step: str | None = None
    reasoning_steps: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    retrieval_events: list[RetrievalEvent] = field(default_factory=list)
    paragraphs: list[Paragraph] = field(default_factory=list)  # the accumulated evidence pool
    iteration: int = 0  # completed reason->retrieve rounds after the initial retrieval
    final_answer: str = ""
    reader_raw_output: str = ""
    cot_answer: str | None = None  # answer written inside the IRCoT CoT (not used for scoring)
    stop_decision: str = ""
    stop_reason: str = ""
    usage: UsageLedger = field(default_factory=UsageLedger)
    latency_s: float = 0.0
    retrieval_latency_s: float = 0.0
    errors: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def retrieval_calls(self) -> int:
        return len(self.retrieval_events)

    @property
    def retrieved_docs_total(self) -> int:
        """Paragraphs returned by the retriever over all calls (before de-duplication)."""
        return sum(len(e.retrieved_pids) for e in self.retrieval_events)

    def record_llm(self, response: LLMResponse) -> None:
        self.usage.add(response)

    def log(self, event: str, **data: Any) -> None:
        self.trace.append({"event": event, **data})

    def to_record(self) -> dict[str, Any]:
        total = self.usage.total()
        return {
            "qid": self.qid,
            "question": self.question,
            "system": self.system,
            "final_answer": self.final_answer,
            "reader_raw_output": self.reader_raw_output,
            "cot_answer": self.cot_answer,
            "reasoning_steps": self.reasoning_steps,
            "queries": self.queries,
            "retrieval_events": [e.to_dict() for e in self.retrieval_events],
            "pool_pids": [p.pid for p in self.paragraphs],
            "pool_titles": [p.title for p in self.paragraphs],
            "iterations": self.iteration,
            "retrieval_calls": self.retrieval_calls,
            "retrieved_docs_total": self.retrieved_docs_total,
            "stop_decision": self.stop_decision,
            "stop_reason": self.stop_reason,
            "llm_calls": total.calls,
            "input_tokens": total.input_tokens + total.cache_read_tokens + total.cache_write_tokens,
            "output_tokens": total.output_tokens,
            "usage": self.usage.to_dict(),
            "latency_s": round(self.latency_s, 6),
            "llm_latency_s": round(total.latency_s, 6),
            "retrieval_latency_s": round(self.retrieval_latency_s, 6),
            "errors": self.errors,
            "trace": self.trace,
            "extra": self.extra,
        }
