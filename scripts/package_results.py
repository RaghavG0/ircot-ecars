#!/usr/bin/env python
"""Zip the run outputs for sharing.

* results_compact.zip: metrics.json, per_question.csv, config.yaml, summary.csv,
  chosen_settings.json and an environment note. Small; enough for the report.
* results_full.zip: the above plus every predictions.jsonl (CoT steps, queries,
  judge verdicts with raw outputs). Use it for error analysis.
"""

from __future__ import annotations

import json
import platform
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ircot_ecars.cli import base_parser, load_or_exit  # noqa: E402

COMPACT = {"metrics.json", "per_question.csv", "config.yaml", "summary.csv", "chosen_settings.json"}


def environment() -> dict[str, str]:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except ImportError:
        info["torch"] = "not installed"
    try:
        import transformers

        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    return info


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Where to write the zip files.")
    args = parser.parse_args()
    config = load_or_exit(args)
    root = Path(config.experiment.output_dir) / config.experiment.name
    files = sorted(p for p in root.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"No run outputs under {root}.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = json.dumps(environment(), indent=2)
    for name, keep in (("results_compact.zip", lambda p: p.name in COMPACT),
                       ("results_full.zip", lambda p: p.name in COMPACT or p.name == "predictions.jsonl")):
        target = args.out_dir / name
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                if keep(path):
                    archive.write(path, Path("results") / path.relative_to(root.parent))
            archive.writestr("results/environment.json", env)
        print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
