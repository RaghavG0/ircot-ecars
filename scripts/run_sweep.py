#!/usr/bin/env python
"""Budget/threshold sweeps for the ECARS experiments (run on the TUNE split to choose settings).

  * fixed-budget control: IRCoT stopped after 1..N retrieval calls
  * ECARS coverage-threshold sweep, for each aggregation
  * optionally the full systems (oner, ircot)

All runs reuse one retriever and one cached LLM client, so repeated prompts
(e.g. the shared initial steps of different budgets) are not paid for twice.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ircot_ecars.cli import load_or_exit, run_parser  # noqa: E402
from ircot_ecars.datasets.loader import load_questions  # noqa: E402
from ircot_ecars.experiments import build_components, run_system, summarise_runs  # noqa: E402
from ircot_ecars.utils.config import Config  # noqa: E402


def with_updates(config: Config, **sections: dict) -> Config:
    data = config.model_dump()
    for section, values in sections.items():
        node = data[section]
        for key, value in values.items():
            if "." in key:
                sub, leaf = key.split(".", 1)
                node[sub][leaf] = value
            else:
                node[key] = value
    return Config.model_validate(data)


def main() -> None:
    parser = run_parser(__doc__)
    parser.add_argument("--budgets", default="1,2,3,4,5,6,7,8", help="Fixed retrieval budgets to run.")
    parser.add_argument("--thresholds", default="0.5,0.75,1.0", help="ECARS coverage thresholds.")
    parser.add_argument("--aggregations", default="fraction,soft_mean", help="ECARS coverage aggregations.")
    parser.add_argument("--with-baselines", action="store_true", help="Also run oner and ircot.")
    args = parser.parse_args()
    config = load_or_exit(args)
    components = build_components(config)
    examples = load_questions(config.data.dataset_dir, args.split, args.limit)

    if args.with_baselines:
        for system in ("oner", "ircot"):
            run_system(config, system, args.split, components=components, examples=examples)
    for budget in [int(b) for b in args.budgets.split(",") if b]:
        cfg = with_updates(config, ircot={"max_retrieval_calls": budget})
        run_system(cfg, "ircot_fixed", args.split, components=components, examples=examples)
    for aggregation in [a for a in args.aggregations.split(",") if a]:
        for threshold in [float(t) for t in args.thresholds.split(",") if t]:
            cfg = with_updates(config, ecars={"coverage.aggregation": aggregation, "coverage.threshold": threshold})
            run_system(cfg, "ecars", args.split, components=components, examples=examples)

    root = Path(config.experiment.output_dir) / config.experiment.name / config.data.dataset / args.split
    rows = summarise_runs(root)
    out = root / "summary.csv"
    if rows:
        with out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {out} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
