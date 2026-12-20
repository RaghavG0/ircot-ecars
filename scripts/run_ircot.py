#!/usr/bin/env python
"""Run the 'ircot' system over a question split and write predictions + metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ircot_ecars.cli import load_or_exit, run_parser  # noqa: E402
from ircot_ecars.experiments import run_system  # noqa: E402


def main() -> None:
    args = run_parser(__doc__).parse_args()
    config = load_or_exit(args)
    metrics = run_system(config, "ircot", split=args.split, limit=args.limit)
    print(json.dumps({"run": metrics["run"], "answer": metrics["answer"],
                      "set_recall": metrics["retrieval"]["set_recall"],
                      "avg_retrieval_calls": metrics["efficiency"]["avg_retrieval_calls"],
                      "avg_llm_calls": metrics["efficiency"]["avg_llm_calls"]}, indent=2))


if __name__ == "__main__":
    main()
