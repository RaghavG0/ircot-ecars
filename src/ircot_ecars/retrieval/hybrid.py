"""Hybrid retrieval: fuse BM25 and dense rankings.

* ``rrf`` – Reciprocal Rank Fusion, score(d) = sum_r 1 / (rrf_k + rank_r(d)),
  with 1-based ranks. Insensitive to score scales; the default.
* ``weighted`` – min-max normalise each retriever's scores over its candidate
  list, then take ``w * bm25 + (1 - w) * dense``.
"""

from __future__ import annotations

from typing import Literal

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.retrieval.base import RetrievedDoc, Retriever


def reciprocal_rank_fusion(rankings: list[list[RetrievedDoc]], rrf_k: int = 60) -> list[tuple[Paragraph, float]]:
    scores: dict[str, float] = {}
    paragraphs: dict[str, Paragraph] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc.pid] = scores.get(doc.pid, 0.0) + 1.0 / (rrf_k + rank)
            paragraphs[doc.pid] = doc.paragraph
    ordered = sorted(scores, key=lambda pid: (-scores[pid], pid))
    return [(paragraphs[pid], scores[pid]) for pid in ordered]


def _min_max(docs: list[RetrievedDoc]) -> dict[str, float]:
    if not docs:
        return {}
    values = [d.score for d in docs]
    lo, hi = min(values), max(values)
    if hi == lo:
        return {d.pid: 1.0 for d in docs}
    return {d.pid: (d.score - lo) / (hi - lo) for d in docs}


def weighted_fusion(sparse: list[RetrievedDoc], dense: list[RetrievedDoc], bm25_weight: float
                    ) -> list[tuple[Paragraph, float]]:
    s_norm, d_norm = _min_max(sparse), _min_max(dense)
    paragraphs = {d.pid: d.paragraph for d in [*sparse, *dense]}
    scores = {pid: bm25_weight * s_norm.get(pid, 0.0) + (1 - bm25_weight) * d_norm.get(pid, 0.0)
              for pid in paragraphs}
    ordered = sorted(scores, key=lambda pid: (-scores[pid], pid))
    return [(paragraphs[pid], scores[pid]) for pid in ordered]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, sparse: Retriever, dense: Retriever, fusion: Literal["rrf", "weighted"] = "rrf",
                 rrf_k: int = 60, bm25_weight: float = 0.5, candidates_per_retriever: int = 50) -> None:
        self.sparse, self.dense = sparse, dense
        self.fusion, self.rrf_k, self.bm25_weight = fusion, rrf_k, bm25_weight
        self.candidates = candidates_per_retriever

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]:
        if k <= 0:
            return []
        n = max(k, self.candidates)
        sparse_hits = self.sparse.retrieve(query, n)
        dense_hits = self.dense.retrieve(query, n)
        if self.fusion == "rrf":
            fused = reciprocal_rank_fusion([sparse_hits, dense_hits], self.rrf_k)
        else:
            fused = weighted_fusion(sparse_hits, dense_hits, self.bm25_weight)
        return [RetrievedDoc(p, s, rank, self.name) for rank, (p, s) in enumerate(fused[:k])]
