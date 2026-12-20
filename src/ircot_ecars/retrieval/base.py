"""Common retrieval types."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ircot_ecars.datasets.schemas import Paragraph

_TOKEN = re.compile(r"\w+", re.UNICODE)

# A small English stopword list (used only when bm25.remove_stopwords is true;
# the IRCoT reproduction keeps it off, like Elasticsearch's standard analyzer).
STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its", "of", "on", "or", "she", "such", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to", "was", "were", "which", "will", "with"]
)


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    """Lower-cased word tokens (Unicode ``\\w+``), roughly Elasticsearch's standard analyzer."""
    tokens = _TOKEN.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


@dataclass(frozen=True)
class RetrievedDoc:
    paragraph: Paragraph
    score: float
    rank: int
    retriever: str

    @property
    def pid(self) -> str:
        return self.paragraph.pid

    @property
    def title(self) -> str:
        return self.paragraph.title

    @property
    def text(self) -> str:
        return self.paragraph.text


@runtime_checkable
class Retriever(Protocol):
    """Anything that maps a query string to a ranked list of paragraphs."""

    name: str

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]: ...


class RetrievalError(RuntimeError):
    """Raised when an index is missing, corrupt or inconsistent with the corpus."""
