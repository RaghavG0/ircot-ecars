"""Score prediction records against gold data and write machine-readable outputs.

Answer metrics use only dataset-provided gold answers; no model-based judging
is involved in evaluation.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from ircot_ecars.datasets.schemas import QAExample
from ircot_ecars.evaluation.answer_metrics import answer_in_text, answer_scores
from ircot_ecars.evaluation.efficiency_metrics import efficiency_summary
from ircot_ecars.evaluation.retrieval_metrics import retrieval_scores
from ircot_ecars.utils.config import PricingConfig

PER_QUESTION_FIELDS = ["qid", "system", "em", "f1", "set_recall", "recall@2", "recall@5", "recall@15", "mrr",
                       "answer_in_pool", "retrieval_calls", "iterations", "llm_calls", "input_tokens",
                       "output_tokens", "latency_s", "stop_decision", "stop_reason", "final_answer", "gold"]


def score_record(record: dict[str, Any], example: QAExample, paragraph_texts: dict[str, str]) -> dict[str, Any]:
    scores: dict[str, Any] = {"qid": record["qid"], "system": record["system"]}
    scores.update(answer_scores(record["final_answer"], example.answers))
    scores.update(retrieval_scores(record["pool_titles"], example.supporting_titles))
    scores["answer_in_pool"] = answer_in_text(example.answers, [paragraph_texts.get(p, "") for p in record["pool_pids"]])
    for key in ("retrieval_calls", "iterations", "llm_calls", "input_tokens", "output_tokens", "latency_s",
                "stop_decision", "stop_reason", "final_answer"):
        scores[key] = record[key]
    scores["gold"] = " | ".join(example.answers)
    return scores


def evaluate_records(records: Sequence[dict[str, Any]], examples: Sequence[QAExample],
                     paragraph_texts: dict[str, str] | None = None, pricing: PricingConfig | None = None
                     ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (aggregate metrics, per-question rows). Records without a gold example raise KeyError."""
    by_qid = {e.qid: e for e in examples}
    texts = paragraph_texts or {}
    rows = []
    for record in records:
        if record["qid"] not in by_qid:
            raise KeyError(f"Prediction for unknown question {record['qid']}")
        rows.append(score_record(record, by_qid[record["qid"]], texts))
    if not rows:
        return {"n": 0}, []
    metric_keys = [k for k, v in rows[0].items() if isinstance(v, float) and k not in ("latency_s",)]
    aggregate: dict[str, Any] = {"n": len(rows), "system": rows[0]["system"]}
    aggregate["answer"] = {k: mean(r[k] for r in rows) for k in ("em", "f1")}
    aggregate["retrieval"] = {k: mean(r[k] for r in rows) for k in metric_keys if k not in ("em", "f1")}
    aggregate["efficiency"] = efficiency_summary(records, pricing)
    return aggregate, rows


def write_outputs(out_dir: str | Path, aggregate: dict[str, Any], rows: Sequence[dict[str, Any]]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(aggregate, indent=2))
    with (out_dir / "per_question.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PER_QUESTION_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
