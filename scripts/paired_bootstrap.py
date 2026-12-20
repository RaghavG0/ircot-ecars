#!/usr/bin/env python
"""Paired bootstrap confidence interval for the difference between two runs.

Reads <split_dir>/<run>/per_question.csv for both runs, pairs questions by qid
and resamples questions with replacement. Prints the mean difference and the
95% interval in percentage points.

    python scripts/paired_bootstrap.py results/published/flan-t5-large_t4/hotpotqa/test ircot oner --metric f1
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def load(path: Path, metric: str) -> dict[str, float]:
    with path.open(newline="") as f:
        return {row["qid"]: float(row[metric]) for row in csv.DictReader(f)}


def paired_bootstrap(
    a: dict[str, float], b: dict[str, float], resamples: int, seed: int
) -> tuple[float, float, float]:
    if set(a) != set(b):
        raise SystemExit(
            f"runs cover different questions ({len(a)} vs {len(b)}, {len(set(a) ^ set(b))} differ)"
        )
    diffs = [a[q] - b[q] for q in sorted(a)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return sum(diffs) / n, means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("split_dir", type=Path, help="Folder holding one subfolder per run.")
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument(
        "--metric", default="f1", help="Column of per_question.csv (f1, em, set_recall, ...)."
    )
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    a = load(args.split_dir / args.run_a / "per_question.csv", args.metric)
    b = load(args.split_dir / args.run_b / "per_question.csv", args.metric)
    mean, lo, hi = paired_bootstrap(a, b, args.resamples, args.seed)
    print(
        f"{args.run_a} - {args.run_b} ({args.metric}, n={len(a)}): "
        f"{100 * mean:+.1f} points, 95% CI [{100 * lo:.1f}, {100 * hi:.1f}]"
    )


if __name__ == "__main__":
    main()
