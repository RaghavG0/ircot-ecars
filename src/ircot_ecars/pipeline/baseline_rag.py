"""One-step retrieval baseline ("OneR QA" in the paper).

The question is the only query: retrieve K paragraphs (optionally reranked by the
configured retriever), then run the same QA reader as IRCoT.
"""

from __future__ import annotations

import time

from ircot_ecars.datasets.schemas import QAExample
from ircot_ecars.pipeline.evidence import EvidencePool
from ircot_ecars.pipeline.state import PipelineState
from ircot_ecars.pipeline.steps import run_reader, run_retrieval
from ircot_ecars.reasoning.reasoning_step import AnswerGenerator, remove_wh_words
from ircot_ecars.retrieval.base import Retriever
from ircot_ecars.utils.config import IRCoTConfig


class BaselineRAGPipeline:
    def __init__(self, retriever: Retriever, reader: AnswerGenerator, k: int, pool_config: IRCoTConfig,
                 system_name: str = "oner") -> None:
        self.retriever = retriever
        self.reader = reader
        self.k = k
        self.pool_config = pool_config
        self.system_name = system_name

    def run(self, example: QAExample) -> PipelineState:
        state = PipelineState(qid=example.qid, question=example.question, system=self.system_name)
        pool = EvidencePool(max(self.pool_config.max_paragraphs, self.k), self.pool_config.skip_paragraph_words,
                            self.pool_config.dedup_threshold)
        start = time.perf_counter()
        query = remove_wh_words(example.question) if self.pool_config.remove_wh_words else example.question
        run_retrieval(state, self.retriever, pool, query, self.k)
        state.stop_decision, state.stop_reason = "STOP", "single_retrieval"
        run_reader(state, self.reader)
        state.latency_s = time.perf_counter() - start
        return state
