"""Efficiency metrics aggregated over prediction records."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import mean, median
from typing import Any

from ircot_ecars.reasoning.llm_client import UsageRecord, estimate_cost
from ircot_ecars.utils.config import PricingConfig


def _mean(values: Sequence[float]) -> float:
    return float(mean(values)) if values else 0.0


def efficiency_summary(records: Sequence[dict[str, Any]], pricing: PricingConfig | None = None) -> dict[str, Any]:
    """Averages per question. Cost is None unless prices are configured."""
    if not records:
        return {}
    summary: dict[str, Any] = {
        "avg_retrieval_calls": _mean([r["retrieval_calls"] for r in records]),
        "avg_iterations": _mean([r["iterations"] for r in records]),
        "avg_reasoning_steps": _mean([len(r["reasoning_steps"]) for r in records]),
        "avg_retrieved_docs": _mean([r["retrieved_docs_total"] for r in records]),
        "avg_pool_size": _mean([len(r["pool_pids"]) for r in records]),
        "total_retrieved_docs": int(sum(r["retrieved_docs_total"] for r in records)),
        "avg_llm_calls": _mean([r["llm_calls"] for r in records]),
        "avg_input_tokens": _mean([r["input_tokens"] for r in records]),
        "avg_output_tokens": _mean([r["output_tokens"] for r in records]),
        "total_input_tokens": int(sum(r["input_tokens"] for r in records)),
        "total_output_tokens": int(sum(r["output_tokens"] for r in records)),
        "avg_latency_s": _mean([r["latency_s"] for r in records]),
        "median_latency_s": float(median([r["latency_s"] for r in records])),
        "avg_llm_latency_s": _mean([r["llm_latency_s"] for r in records]),
        "error_rate": _mean([1.0 if r["errors"] else 0.0 for r in records]),
    }
    purposes: dict[str, list[int]] = {}
    for r in records:
        for purpose, usage in r["usage"]["by_purpose"].items():
            purposes.setdefault(purpose, []).append(usage["calls"])
    summary["avg_llm_calls_by_purpose"] = {p: sum(v) / len(records) for p, v in purposes.items()}
    stops: dict[str, int] = {}
    for r in records:
        key = f"{r['stop_decision']}:{r['stop_reason']}"
        stops[key] = stops.get(key, 0) + 1
    summary["stop_reasons"] = stops
    if pricing is not None:
        costs = []
        for r in records:
            total = r["usage"]["total"]
            usage = UsageRecord(**{k: total[k] for k in UsageRecord.__dataclass_fields__ if k in total})
            costs.append(estimate_cost(usage, pricing))
        summary["avg_cost_usd"] = None if any(c is None for c in costs) else _mean([c for c in costs if c is not None])
    return summary
