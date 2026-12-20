#!/usr/bin/env python
"""Offline end-to-end smoke test: no downloads, no GPU, no API key.

Runs one-shot RAG, IRCoT and IRCoT + ECARS on a 4-question synthetic fixture
with BM25 and a scripted mock LLM, then prints the metrics. The numbers only
show that the pipeline runs end to end; they say nothing about model quality.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ircot_ecars.datasets.loader import load_questions  # noqa: E402
from ircot_ecars.experiments import build_components, run_system  # noqa: E402
from ircot_ecars.reasoning.llm_client import ScriptedLLM  # noqa: E402
from ircot_ecars.reasoning.mock_script import make_scripted_responder  # noqa: E402
from ircot_ecars.utils.config import load_config  # noqa: E402


def main() -> None:
    config = load_config(ROOT / "configs" / "smoke.yaml",
                         [f"data.processed_dir={ROOT / 'tests/fixtures/processed'}",
                          f"experiment.output_dir={ROOT / 'results/smoke'}",
                          f"retrieval.index_dir={ROOT / '.cache/smoke_indexes'}"])
    shutil.rmtree(config.experiment.output_dir, ignore_errors=True)
    script = json.loads((ROOT / "tests" / "fixtures" / "mock_script.json").read_text())
    llm = ScriptedLLM(make_scripted_responder(script), max_new_tokens=50, context_window=100_000)
    components = build_components(config, llm=llm)
    examples = load_questions(config.data.dataset_dir, "tune") + load_questions(config.data.dataset_dir, "test")
    print(f"{'system':<10} {'EM':>5} {'F1':>5} {'recall':>7} {'ret.calls':>9} {'LLM calls':>9}")
    for system in ("oner", "ircot", "ecars"):
        m = run_system(config, system, split="smoke", components=components, examples=examples)
        print(f"{system:<10} {m['answer']['em']:5.2f} {m['answer']['f1']:5.2f} {m['retrieval']['set_recall']:7.2f} "
              f"{m['efficiency']['avg_retrieval_calls']:9.2f} {m['efficiency']['avg_llm_calls']:9.2f}")
    print(f"\nOutputs: {config.experiment.output_dir}  (mock LLM: these numbers test plumbing only)")


if __name__ == "__main__":
    main()
