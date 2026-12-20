#!/usr/bin/env python
"""Pick the ECARS setting to report, using the TUNE split only.

Rule (fixed before looking at test): the ECARS run with the highest answer F1 on
tune; ties go to fewer average retrieval calls, then to the higher threshold.
Writes chosen_settings.json next to the tune runs and prints the --set flags.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ircot_ecars.cli import base_parser, load_or_exit  # noqa: E402
from ircot_ecars.experiments import summarise_runs  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    config = load_or_exit(args)
    root = Path(config.experiment.output_dir) / config.experiment.name / config.data.dataset / "tune"
    rows = [r for r in summarise_runs(root) if r["system"] == "ecars"]
    if not rows:
        raise SystemExit(f"No ECARS runs on the tune split under {root}; run the tune sweep first.")
    for row in rows:
        snapshot = yaml.safe_load((root / row["run"].rsplit("/", 1)[-1] / "config.yaml").read_text())
        row["aggregation"] = snapshot["ecars"]["coverage"]["aggregation"]
        row["threshold"] = snapshot["ecars"]["coverage"]["threshold"]
    best = max(rows, key=lambda r: (round(r["f1"], 4), -r["avg_retrieval_calls"], r["threshold"]))
    chosen = {"aggregation": best["aggregation"], "threshold": best["threshold"], "tune_run": best["run"],
              "tune_f1": best["f1"], "tune_avg_retrieval_calls": best["avg_retrieval_calls"],
              "rule": "max tune F1; ties: fewer retrieval calls, then higher threshold",
              "candidates": [{k: r[k] for k in ("run", "f1", "set_recall", "avg_retrieval_calls")} for r in rows]}
    (root / "chosen_settings.json").write_text(json.dumps(chosen, indent=2))
    print(json.dumps({k: chosen[k] for k in ("aggregation", "threshold", "tune_f1", "tune_avg_retrieval_calls")}))
    print(f"--aggregations {chosen['aggregation']} --thresholds {chosen['threshold']:g}")


if __name__ == "__main__":
    main()
