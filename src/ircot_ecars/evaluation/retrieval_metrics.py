"""Retrieval metrics against gold supporting paragraphs (identified by title).

* ``set_recall`` – the paper's metric: recall of gold titles in the final
  (unranked, at most 15) paragraph set.
* ``recall_at_k`` / ``precision_at_k`` / ``mrr`` / ``ndcg_at_k`` – ranked
  metrics. For IRCoT the "ranking" is the order in which paragraphs entered
  the pool, which the paper argues is not a true ranking (§4.1, footnote 7);
  we report them for completeness and for the one-shot baseline.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence


def _norm_title(title: str) -> str:
    return re.sub(r"\s+", "", title.lower())


def _relevance(ranked_titles: Sequence[str], gold_titles: Sequence[str]) -> list[int]:
    gold = {_norm_title(t) for t in gold_titles}
    seen: set[str] = set()
    rel = []
    for t in ranked_titles:
        n = _norm_title(t)
        rel.append(1 if n in gold and n not in seen else 0)
        seen.add(n)
    return rel


def set_recall(retrieved_titles: Sequence[str], gold_titles: Sequence[str]) -> float:
    gold = {_norm_title(t) for t in gold_titles}
    if not gold:
        return 0.0
    return len(gold & {_norm_title(t) for t in retrieved_titles}) / len(gold)


def recall_at_k(ranked_titles: Sequence[str], gold_titles: Sequence[str], k: int) -> float:
    return set_recall(list(ranked_titles)[:k], gold_titles)


def precision_at_k(ranked_titles: Sequence[str], gold_titles: Sequence[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(_relevance(list(ranked_titles)[:k], gold_titles)) / k


def mrr(ranked_titles: Sequence[str], gold_titles: Sequence[str]) -> float:
    for rank, rel in enumerate(_relevance(ranked_titles, gold_titles), start=1):
        if rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_titles: Sequence[str], gold_titles: Sequence[str], k: int) -> float:
    rel = _relevance(list(ranked_titles)[:k], gold_titles)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    n_gold = len({_norm_title(t) for t in gold_titles})
    ideal = sum(1 / math.log2(i + 2) for i in range(min(n_gold, k)))
    return dcg / ideal if ideal > 0 else 0.0


def retrieval_scores(ranked_titles: Sequence[str], gold_titles: Sequence[str], ks: Sequence[int] = (2, 5, 10, 15)
                     ) -> dict[str, float]:
    scores = {"set_recall": set_recall(ranked_titles, gold_titles), "mrr": mrr(ranked_titles, gold_titles)}
    for k in ks:
        scores[f"recall@{k}"] = recall_at_k(ranked_titles, gold_titles, k)
        scores[f"precision@{k}"] = precision_at_k(ranked_titles, gold_titles, k)
        scores[f"ndcg@{k}"] = ndcg_at_k(ranked_titles, gold_titles, k)
    return scores
