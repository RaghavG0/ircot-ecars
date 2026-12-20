from __future__ import annotations

import pytest

from ircot_ecars.datasets.schemas import QAExample
from ircot_ecars.evaluation.answer_metrics import (
    answer_in_text,
    answer_scores,
    exact_match,
    normalize_answer,
    token_f1,
)
from ircot_ecars.evaluation.efficiency_metrics import efficiency_summary
from ircot_ecars.evaluation.evaluator import evaluate_records, write_outputs
from ircot_ecars.evaluation.retrieval_metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k, set_recall
from ircot_ecars.utils.config import PricingConfig


def test_normalize_answer_official_rules():
    assert normalize_answer("The  Walls, and Bridges!") == "walls and bridges"
    assert normalize_answer("An apple") == "apple"


def test_em_and_f1():
    assert exact_match("the Eiffel Tower", "Eiffel tower") == 1.0
    assert token_f1("Steven Spielberg", "Spielberg") == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert token_f1("", "") == 1.0 and token_f1("x", "") == 0.0
    assert token_f1("Paris", "London") == 0.0
    scores = answer_scores("Spielberg", ["Steven Spielberg", "Spielberg"])
    assert scores == {"em": 1.0, "f1": 1.0}
    with pytest.raises(ValueError):
        answer_scores("x", [])


def test_answer_in_text():
    assert answer_in_text(["France"], ["Paris is in France."]) == 1.0
    assert answer_in_text(["France", "Germany"], ["Paris is in France."]) == 0.5
    assert answer_in_text([], ["x"]) == 0.0


def test_retrieval_metrics_hand_computed():
    ranked = ["A", "X", "B", "Y"]
    gold = ["A", "B"]
    assert set_recall(ranked, gold) == 1.0
    assert recall_at_k(ranked, gold, 1) == 0.5
    assert precision_at_k(ranked, gold, 2) == 0.5
    assert mrr(["X", "B"], gold) == 0.5 and mrr(["X"], gold) == 0.0
    # DCG = 1 + 1/log2(4) = 1.5 ; IDCG = 1 + 1/log2(3)
    assert ndcg_at_k(ranked, gold, 4) == pytest.approx(1.5 / (1 + 1 / 1.584962500721156))
    assert set_recall(["a "], ["A"]) == 1.0  # title normalisation (case, spaces)
    assert set_recall([], []) == 0.0
    with pytest.raises(ValueError):
        precision_at_k(ranked, gold, 0)


def test_duplicate_titles_count_once():
    assert precision_at_k(["A", "A"], ["A"], 2) == 0.5


def _record(qid, answer, titles, calls=2, errors=()):
    return {"qid": qid, "system": "ircot", "final_answer": answer, "pool_titles": titles, "pool_pids": [],
            "retrieval_calls": calls, "iterations": calls - 1, "reasoning_steps": ["a"] * (calls - 1),
            "retrieved_docs_total": calls * 2, "llm_calls": calls + 1, "input_tokens": 100, "output_tokens": 10,
            "latency_s": 1.0, "llm_latency_s": 0.5, "errors": list(errors), "stop_decision": "STOP",
            "stop_reason": "cot_answered",
            "usage": {"total": {"calls": calls + 1, "input_tokens": 100, "output_tokens": 10, "cache_read_tokens": 0,
                                "cache_write_tokens": 0, "latency_s": 0.5, "errors": 0},
                      "by_purpose": {"reason": {"calls": calls}, "read": {"calls": 1}}}}


def test_evaluator_and_efficiency(tmp_path):
    examples = [QAExample("a", "q", ["Paris"], ["P"]), QAExample("b", "q", ["Rome"], ["R", "I"])]
    records = [_record("a", "Paris", ["P"], 2), _record("b", "Milan", ["R"], 4, errors=["x"])]
    agg, rows = evaluate_records(records, examples, pricing=PricingConfig(input_per_mtok=1, output_per_mtok=1))
    assert agg["n"] == 2 and agg["answer"]["em"] == 0.5
    assert agg["retrieval"]["set_recall"] == 0.75
    eff = agg["efficiency"]
    assert eff["avg_retrieval_calls"] == 3 and eff["avg_llm_calls"] == 4 and eff["error_rate"] == 0.5
    assert eff["avg_llm_calls_by_purpose"] == {"reason": 3, "read": 1}
    assert eff["avg_cost_usd"] == pytest.approx(110 / 1e6)
    assert efficiency_summary([]) == {}
    write_outputs(tmp_path, agg, rows)
    assert (tmp_path / "metrics.json").is_file() and (tmp_path / "per_question.csv").read_text().count("\n") == 3
    with pytest.raises(KeyError):
        evaluate_records([_record("zzz", "x", [])], examples)
