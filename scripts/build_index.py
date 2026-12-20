#!/usr/bin/env python
"""Build (or rebuild) the retrieval index for the configured corpus and method."""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ircot_ecars.cli import base_parser, load_or_exit  # noqa: E402
from ircot_ecars.datasets.loader import load_questions  # noqa: E402
from ircot_ecars.experiments import index_dir_for, load_retrieval_corpus  # noqa: E402
from ircot_ecars.retrieval.factory import build_retriever  # noqa: E402
from ircot_ecars.utils.logging import get_logger  # noqa: E402

logger = get_logger("build_index")


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--force", action="store_true", help="Delete an existing index first.")
    args = parser.parse_args()
    config = load_or_exit(args)
    corpus = load_retrieval_corpus(config)
    index_dir = index_dir_for(config)
    if args.force and index_dir.exists():
        shutil.rmtree(index_dir)
    start = time.perf_counter()
    retriever = build_retriever(config.retrieval, corpus, index_dir)
    logger.info("%s index over %d paragraphs ready in %s (%.1fs)", retriever.name, len(corpus), index_dir,
                time.perf_counter() - start)
    # Sanity check: retrieve for the first tune question and show whether its gold titles come back.
    try:
        example = load_questions(config.data.dataset_dir, "tune", 1)[0]
    except (FileNotFoundError, IndexError):
        return
    gold = set(example.supporting_titles)
    logger.info("Sample query (first tune question): %s", example.question)
    for doc in retriever.retrieve(example.question, 5):
        logger.info("  %.3f %s%s", doc.score, doc.title, "  [gold]" if doc.title in gold else "")


if __name__ == "__main__":
    main()
