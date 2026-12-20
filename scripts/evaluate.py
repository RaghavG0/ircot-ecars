#!/usr/bin/env python
"""Re-score saved predictions and/or collect every run's metrics into one CSV.

  python scripts/evaluate.py --runs results/runs --out results/summary.csv
  python scripts/evaluate.py --predictions results/runs/.../predictions.jsonl --config configs/default.yaml
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ircot_ecars.cli import base_parser, load_or_exit  # noqa: E402
from ircot_ecars.datasets.loader import load_corpus, load_questions  # noqa: E402
from ircot_ecars.evaluation.evaluator import evaluate_records, write_outputs  # noqa: E402
from ircot_ecars.experiments import summarise_runs  # noqa: E402
from ircot_ecars.utils.logging import read_jsonl  # noqa: E402


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"), help="Root folder of run outputs.")
    parser.add_argument("--out", type=Path, default=Path("results/summary.csv"))
    parser.add_argument("--predictions", type=Path, help="Re-score this predictions.jsonl in place.")
    args = parser.parse_args()

    if args.predictions:
        config = load_or_exit(args)
        records = read_jsonl(args.predictions)
        qids = {r["qid"] for r in records}
        examples = [e for split in ("tune", "test") for e in load_questions(config.data.dataset_dir, split)
                    if e.qid in qids]
        texts = {p.pid: p.text for p in load_corpus(config.data.dataset_dir)}
        aggregate, rows = evaluate_records(records, examples, texts, config.llm.pricing)
        write_outputs(args.predictions.parent, aggregate, rows)
        print(json.dumps({k: aggregate[k] for k in ("n", "answer", "retrieval")}, indent=2))

    rows = summarise_runs(args.runs)
    if not rows:
        print(f"No metrics.json files under {args.runs}. Run an experiment first.")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.out} with {len(rows)} runs")


if __name__ == "__main__":
    main()
