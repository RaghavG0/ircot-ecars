#!/usr/bin/env python
"""Prepare a small, reproducible multi-hop QA subset and its pooled retrieval corpus.

Outputs (in data/processed/<dataset>/):
  questions_tune.jsonl   tuning questions (prompt/threshold selection only)
  questions_test.jsonl   held-out test questions (final numbers only)
  corpus.jsonl           paragraphs pooled from the contexts of tune + test + extra questions
  manifest.json          source, checksums, seed and counts

HotpotQA (distractor dev set) is downloaded from the Hugging Face Hub when no
--raw-path is given. For 2WikiMultihopQA and MuSiQue, download the official
dev files yourself (see data/README.md) and pass --raw-path.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ircot_ecars.cli import base_parser, load_or_exit  # noqa: E402
from ircot_ecars.datasets.loader import (  # noqa: E402
    HOTPOTQA_DEV_DISTRACTOR_URL,
    corpus_path,
    load_raw_dataset,
    questions_path,
)
from ircot_ecars.datasets.preprocessing import build_pooled_corpus, split_questions  # noqa: E402
from ircot_ecars.reasoning.prompts import all_demonstration_qids  # noqa: E402
from ircot_ecars.utils.logging import get_logger, write_jsonl  # noqa: E402

logger = get_logger("prepare_data")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--raw-path", type=Path, help="Raw dataset file (JSON, JSONL or parquet).")
    parser.add_argument("--format", choices=["hotpotqa", "2wikimultihopqa", "musique", "ircot"],
                        help="Raw file format (defaults to the dataset name).")
    args = parser.parse_args()
    config = load_or_exit(args)
    data = config.data
    fmt = args.format or data.dataset

    raw_path = args.raw_path
    if raw_path is None:
        if data.dataset != "hotpotqa":
            parser.error(f"--raw-path is required for {data.dataset}; see data/README.md for download links.")
        raw_path = Path("data/raw/hotpotqa/hotpot_dev_distractor.parquet")
        if not raw_path.is_file():
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Downloading HotpotQA dev (distractor) from the Hugging Face Hub ...")
            urllib.request.urlretrieve(HOTPOTQA_DEV_DISTRACTOR_URL, raw_path)

    examples = load_raw_dataset(raw_path, fmt)
    logger.info("Loaded %d answerable questions from %s", len(examples), raw_path)
    demo_qids = all_demonstration_qids(data.dataset)
    tune, test = split_questions(examples, data.tune_questions, data.test_questions, config.experiment.seed,
                                 exclude_qids=demo_qids)
    used = {e.qid for e in tune} | {e.qid for e in test}
    rest = sorted((e for e in examples if e.qid not in used and e.qid not in demo_qids), key=lambda e: e.qid)

    random.Random(config.experiment.seed + 1).shuffle(rest)
    extra = rest[: data.extra_corpus_questions]
    corpus = build_pooled_corpus([tune, test, extra])

    out = data.dataset_dir
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(questions_path(out, "tune"), (e.to_dict() for e in tune))
    write_jsonl(questions_path(out, "test"), (e.to_dict() for e in test))
    write_jsonl(corpus_path(out), (p.to_dict() for p in corpus))
    manifest = {
        "dataset": data.dataset, "source_file": str(raw_path), "source_sha256": sha256(raw_path),
        "seed": config.experiment.seed, "n_source_questions": len(examples), "n_tune": len(tune),
        "n_test": len(test), "n_extra_corpus_questions": len(extra), "n_corpus_paragraphs": len(corpus),
        "excluded_demonstration_qids": len(demo_qids & {e.qid for e in examples}),
        "corpus_construction": "union of the dataset-provided context paragraphs (gold + distractors) of the "
                               "tune, test and extra questions, de-duplicated by content",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("Wrote %s: %d tune, %d test, %d corpus paragraphs", out, len(tune), len(test), len(corpus))

if __name__ == "__main__":
    main()
