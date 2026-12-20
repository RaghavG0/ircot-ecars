"""Answer metrics: SQuAD-style normalisation, exact match and token F1.

Same normalisation as the official IRCoT code (``metrics/squad_answer_em_f1.py``):
lower-case, remove punctuation and the articles a/an/the, collapse whitespace.
With several gold answers (aliases), the best score over them is used.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Sequence

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        # SQuAD convention: F1 is 1 if both are empty, else 0.
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_over_golds(metric, prediction: str, golds: Sequence[str]) -> float:
    if not golds:
        raise ValueError("At least one gold answer is required")
    return max(metric(prediction, g) for g in golds)


def answer_scores(prediction: str, golds: Sequence[str]) -> dict[str, float]:
    return {"em": best_over_golds(exact_match, prediction, golds), "f1": best_over_golds(token_f1, prediction, golds)}


def answer_in_text(golds: Sequence[str], texts: Sequence[str]) -> float:
    """Official AnswerSupportRecall: share of gold answers appearing in at least one retrieved paragraph."""
    if not golds:
        return 0.0

    def clean(t: str) -> str:
        return re.sub(" +", " ", t.lower().strip())

    covered = 0
    for gold in golds:
        for text in texts:
            if clean(gold) in clean(text) or normalize_answer(gold) in normalize_answer(text):
                covered += 1
                break
    return covered / len(golds)
