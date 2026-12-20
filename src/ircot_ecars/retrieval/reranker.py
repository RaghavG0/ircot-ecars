"""Cross-encoder reranking of a first-stage candidate list."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from ircot_ecars.retrieval.base import RetrievedDoc, Retriever
from ircot_ecars.retrieval.dense import paragraph_to_passage


class PairScorer(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderScorer:
    """``sentence_transformers.CrossEncoder`` (imported lazily)."""

    def __init__(self, model_name: str, batch_size: int = 32, device: str | None = None) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("Reranking needs `pip install sentence-transformers`.") from exc
        self.model = CrossEncoder(model_name, device=device)
        self.name = model_name
        self.batch_size = batch_size

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self.model.predict([(query, p) for p in passages], batch_size=self.batch_size)
        return [float(s) for s in scores]


def rerank(query: str, docs: Sequence[RetrievedDoc], scorer: PairScorer, top_k: int) -> list[RetrievedDoc]:
    """Re-order ``docs`` by cross-encoder score; ties keep the first-stage order."""
    if not docs:
        return []
    scores = scorer.score(query, [paragraph_to_passage(d.paragraph) for d in docs])
    order = sorted(range(len(docs)), key=lambda i: (-scores[i], i))[:top_k]
    return [RetrievedDoc(docs[i].paragraph, scores[i], rank, f"{docs[i].retriever}+rerank")
            for rank, i in enumerate(order)]


class RerankingRetriever:
    """Retrieve ``candidates`` with a first-stage retriever, return the reranked top ``k``."""

    def __init__(self, base: Retriever, scorer: PairScorer, candidates: int = 50) -> None:
        self.base, self.scorer, self.candidates = base, scorer, candidates
        self.name = f"{base.name}+rerank"

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]:
        if k <= 0:
            return []
        first_stage = self.base.retrieve(query, max(k, self.candidates))
        return rerank(query, first_stage, self.scorer, k)
