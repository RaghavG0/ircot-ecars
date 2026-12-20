"""End-to-end smoke test: data files -> BM25 index -> three systems -> metrics, with a scripted LLM."""

from __future__ import annotations

import json
from pathlib import Path

from ircot_ecars.experiments import build_components, run_system, summarise_runs
from ircot_ecars.reasoning.llm_client import ScriptedLLM
from ircot_ecars.reasoning.mock_script import make_scripted_responder
from ircot_ecars.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_three_systems(tmp_path, fixture_questions, mock_script):
    config = load_config(ROOT / "configs" / "smoke.yaml", [
        f"data.processed_dir={ROOT / 'tests' / 'fixtures' / 'processed'}",
        f"experiment.output_dir={tmp_path / 'runs'}", f"retrieval.index_dir={tmp_path / 'idx'}"])
    llm = ScriptedLLM(make_scripted_responder(mock_script), context_window=100_000)
    components = build_components(config, llm=llm)
    results = {s: run_system(config, s, "smoke", components=components, examples=fixture_questions)
               for s in ("oner", "ircot", "ecars")}
    for metrics in results.values():
        assert metrics["n"] == len(fixture_questions)
        assert 0.0 <= metrics["answer"]["f1"] <= 1.0
    # ECARS never uses more retrieval calls than IRCoT with the same scripted model ...
    assert results["ecars"]["efficiency"]["avg_retrieval_calls"] <= results["ircot"]["efficiency"]["avg_retrieval_calls"]
    # ... but its decomposition and judge calls are counted.
    assert "judge" in results["ecars"]["efficiency"]["avg_llm_calls_by_purpose"]
    rows = summarise_runs(tmp_path / "runs")
    assert {r["system"] for r in rows} == {"oner", "ircot", "ecars"}
    # Resuming: a second run finds every question done and makes no new LLM calls.
    calls_before = len(llm.prompts)
    run_system(config, "ircot", "smoke", components=components, examples=fixture_questions)
    assert len(llm.prompts) == calls_before
    pred = tmp_path / "runs" / "smoke" / "hotpotqa" / "smoke" / "ecars_fraction1_llm" / "predictions.jsonl"
    record = json.loads(pred.read_text().splitlines()[0])
    for key in ("question", "reasoning_steps", "queries", "pool_pids", "iterations", "final_answer", "usage",
                "latency_s", "extra"):
        assert key in record
