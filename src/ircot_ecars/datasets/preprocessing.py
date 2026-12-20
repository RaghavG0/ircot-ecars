"""Text cleaning, chunking, deterministic splits and pooled-corpus construction."""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections.abc import Iterable, Sequence

from ircot_ecars.datasets.schemas import Paragraph, QAExample

_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalise Unicode (NFKC), drop control characters, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t ")
    return _WS.sub(" ", text).strip()


def paragraph_id(title: str, text: str) -> str:
    """Stable id derived from content, so the same paragraph always gets the same id."""
    digest = hashlib.sha1(f"{title}\n{text}".encode()).hexdigest()[:16]
    return f"p_{digest}"


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split ``text`` into windows of ``chunk_size`` words sharing ``overlap`` words.

    The last window may be shorter. Text shorter than one window is returned as is.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_paragraphs(paragraphs: Iterable[Paragraph], chunk_size: int, overlap: int) -> list[Paragraph]:
    """Chunk every paragraph; each chunk keeps the paragraph's title and source id."""
    out: list[Paragraph] = []
    for para in paragraphs:
        pieces = chunk_words(para.text, chunk_size, overlap)
        if len(pieces) <= 1:
            out.append(Paragraph(para.pid, para.title, para.text, para.source_pid or para.pid))
            continue
        for i, piece in enumerate(pieces):
            out.append(Paragraph(f"{para.pid}#c{i}", para.title, piece, para.source_pid or para.pid))
    return out


def split_questions(
    examples: Sequence[QAExample], n_tune: int, n_test: int, seed: int, exclude_qids: Iterable[str] = ()
) -> tuple[list[QAExample], list[QAExample]]:
    """Draw disjoint tuning and test subsets with a fixed seed.

    ``exclude_qids`` removes questions that appear as few-shot demonstrations,
    so no prompt example is ever evaluated.
    """
    excluded = set(exclude_qids)
    pool = sorted((e for e in examples if e.qid not in excluded), key=lambda e: e.qid)
    if n_tune + n_test > len(pool):
        raise ValueError(f"Requested {n_tune}+{n_test} questions but only {len(pool)} are available")
    rng = random.Random(seed)
    rng.shuffle(pool)
    tune, test = pool[:n_tune], pool[n_tune : n_tune + n_test]
    assert not {e.qid for e in tune} & {e.qid for e in test}
    return tune, test


def build_pooled_corpus(example_groups: Iterable[Iterable[QAExample]]) -> list[Paragraph]:
    """Union of all context paragraphs, de-duplicated by content id, in a stable order."""
    seen: dict[str, Paragraph] = {}
    for group in example_groups:
        for example in group:
            for para in example.contexts:
                if para.pid not in seen:
                    seen[para.pid] = para
    return [seen[pid] for pid in sorted(seen)]
