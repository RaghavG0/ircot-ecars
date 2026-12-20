"""The IRCoT paragraph pool: accumulation rules from the official ``RetrieveAndResetParagraphsParticipant``.

A retrieved paragraph is added unless
* it is longer than ``skip_paragraph_words`` words (official: 600),
* it is the same as, or a near-duplicate of, a paragraph already in the pool
  (rapidfuzz ``ratio`` >= 90 on both title and text), or
* the pool already holds ``max_paragraphs`` paragraphs (official: 15).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from rapidfuzz import fuzz

from ircot_ecars.datasets.schemas import Paragraph


def is_near_duplicate(pool: Iterable[Paragraph], candidate: Paragraph, threshold: float = 90.0) -> bool:
    for existing in pool:
        if existing.pid == candidate.pid or (existing.title == candidate.title and existing.text == candidate.text):
            return True
        if fuzz.ratio(existing.title, candidate.title) >= threshold and \
                fuzz.ratio(existing.text, candidate.text) >= threshold:
            return True
    return False


class EvidencePool:
    def __init__(self, max_paragraphs: int = 15, skip_paragraph_words: int = 600,
                 dedup_threshold: float = 90.0) -> None:
        self.max_paragraphs = max_paragraphs
        self.skip_paragraph_words = skip_paragraph_words
        self.dedup_threshold = dedup_threshold
        self.paragraphs: list[Paragraph] = []

    def __len__(self) -> int:
        return len(self.paragraphs)

    @property
    def is_full(self) -> bool:
        return len(self.paragraphs) >= self.max_paragraphs

    def add(self, candidates: Iterable[Paragraph]) -> tuple[list[Paragraph], dict[str, int]]:
        """Add candidates in order. Returns (added paragraphs, counts of skip reasons)."""
        added: list[Paragraph] = []
        skipped: Counter[str] = Counter()
        for para in candidates:
            if len(para.text.split(" ")) > self.skip_paragraph_words:
                skipped["too_long"] += 1
            elif is_near_duplicate(self.paragraphs, para, self.dedup_threshold):
                skipped["duplicate"] += 1
            elif self.is_full:
                skipped["pool_full"] += 1
            else:
                self.paragraphs.append(para)
                added.append(para)
        return added, dict(skipped)
