"""Okapi BM25 over title and text fields, implemented with numpy.

This replaces the Elasticsearch BM25 server used by the official IRCoT code.
Like the official ``title_paragraph_text`` query, a document's score is the sum
of a BM25 score on its text field and a BM25 score on its title field. IDF uses
Lucene's non-negative form ``log(1 + (N - df + 0.5) / (df + 0.5))``. Scores are
close to, but not identical with, Elasticsearch's (no field-length encoding
quantisation, different tokenizer details).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.retrieval.base import RetrievalError, RetrievedDoc, tokenize


class _FieldIndex:
    """Inverted index for one field, stored in CSR form (offsets into flat arrays)."""

    def __init__(self, docs_tokens: Sequence[list[str]]) -> None:
        self.n_docs = len(docs_tokens)
        self.doc_len = np.array([len(t) for t in docs_tokens], dtype=np.float32)
        self.avg_len = float(self.doc_len.mean()) if self.n_docs and self.doc_len.sum() > 0 else 1.0
        postings: dict[str, list[tuple[int, int]]] = {}
        for doc_id, tokens in enumerate(docs_tokens):
            for term, tf in Counter(tokens).items():
                postings.setdefault(term, []).append((doc_id, tf))
        self.vocab: dict[str, int] = {}
        offsets = [0]
        doc_ids: list[int] = []
        tfs: list[int] = []
        for term_id, term in enumerate(sorted(postings)):
            self.vocab[term] = term_id
            for doc_id, tf in postings[term]:
                doc_ids.append(doc_id)
                tfs.append(tf)
            offsets.append(len(doc_ids))
        self.offsets = np.array(offsets, dtype=np.int64)
        self.doc_ids = np.array(doc_ids, dtype=np.int32)
        self.tfs = np.array(tfs, dtype=np.float32)

    def df(self, term_id: int) -> int:
        return int(self.offsets[term_id + 1] - self.offsets[term_id])

    def add_scores(self, scores: np.ndarray, query_terms: Counter[str], k1: float, b: float, weight: float) -> None:
        for term, qtf in query_terms.items():
            term_id = self.vocab.get(term)
            if term_id is None:
                continue
            start, end = self.offsets[term_id], self.offsets[term_id + 1]
            docs = self.doc_ids[start:end]
            tf = self.tfs[start:end]
            df = end - start
            idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))
            norm = k1 * (1.0 - b + b * self.doc_len[docs] / self.avg_len)
            scores[docs] += weight * qtf * idf * tf * (k1 + 1.0) / (tf + norm)

    # -- persistence
    def to_arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {f"{prefix}_offsets": self.offsets, f"{prefix}_doc_ids": self.doc_ids,
                f"{prefix}_tfs": self.tfs, f"{prefix}_doc_len": self.doc_len}

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], prefix: str, vocab: dict[str, int]) -> _FieldIndex:
        obj = cls.__new__(cls)
        obj.offsets = arrays[f"{prefix}_offsets"]
        obj.doc_ids = arrays[f"{prefix}_doc_ids"]
        obj.tfs = arrays[f"{prefix}_tfs"]
        obj.doc_len = arrays[f"{prefix}_doc_len"]
        obj.n_docs = len(obj.doc_len)
        obj.avg_len = float(obj.doc_len.mean()) if obj.n_docs and obj.doc_len.sum() > 0 else 1.0
        obj.vocab = vocab
        return obj


class BM25Retriever:
    """BM25 retriever. Build with :meth:`build`, persist with :meth:`save` / :meth:`load`."""

    name = "bm25"

    def __init__(self, paragraphs: Sequence[Paragraph], text_index: _FieldIndex, title_index: _FieldIndex,
                 k1: float = 1.2, b: float = 0.75, remove_stopwords: bool = False,
                 title_weight: float = 1.0) -> None:
        if len(paragraphs) != text_index.n_docs or len(paragraphs) != title_index.n_docs:
            raise RetrievalError("BM25 index size does not match the number of paragraphs")
        self.paragraphs = list(paragraphs)
        self.text_index = text_index
        self.title_index = title_index
        self.k1, self.b = k1, b
        self.remove_stopwords = remove_stopwords
        self.title_weight = title_weight

    @classmethod
    def build(cls, paragraphs: Sequence[Paragraph], k1: float = 1.2, b: float = 0.75,
              remove_stopwords: bool = False, title_weight: float = 1.0) -> BM25Retriever:
        text_tokens = [tokenize(p.text, remove_stopwords) for p in paragraphs]
        title_tokens = [tokenize(p.title, remove_stopwords) for p in paragraphs]
        return cls(paragraphs, _FieldIndex(text_tokens), _FieldIndex(title_tokens), k1, b,
                   remove_stopwords, title_weight)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every paragraph for ``query`` (zeros for an empty query)."""
        scores = np.zeros(len(self.paragraphs), dtype=np.float32)
        terms = Counter(tokenize(query, self.remove_stopwords))
        if not terms:
            return scores
        self.text_index.add_scores(scores, terms, self.k1, self.b, 1.0)
        if self.title_weight > 0:
            self.title_index.add_scores(scores, terms, self.k1, self.b, self.title_weight)
        return scores

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]:
        if k <= 0:
            return []
        scores = self.scores(query)
        positive = np.flatnonzero(scores > 0)
        if positive.size == 0:
            return []
        # Sort by score descending, then by index for deterministic ties.
        order = positive[np.lexsort((positive, -scores[positive]))][:k]
        return [RetrievedDoc(self.paragraphs[i], float(scores[i]), rank, self.name)
                for rank, i in enumerate(order)]

    # -- persistence
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {**self.text_index.to_arrays("text"), **self.title_index.to_arrays("title")}
        np.savez_compressed(directory / "bm25_arrays.npz", **arrays)  # type: ignore[arg-type]
        meta = {"k1": self.k1, "b": self.b, "remove_stopwords": self.remove_stopwords,
                "title_weight": self.title_weight, "pids": [p.pid for p in self.paragraphs],
                "text_vocab": self.text_index.vocab, "title_vocab": self.title_index.vocab}
        (directory / "bm25_meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory: str | Path, paragraphs: Sequence[Paragraph]) -> BM25Retriever:
        directory = Path(directory)
        meta_path, arrays_path = directory / "bm25_meta.json", directory / "bm25_arrays.npz"
        if not meta_path.is_file() or not arrays_path.is_file():
            raise RetrievalError(f"No BM25 index in {directory}. Run scripts/build_index.py.")
        meta = json.loads(meta_path.read_text())
        if meta["pids"] != [p.pid for p in paragraphs]:
            raise RetrievalError(f"BM25 index in {directory} was built for a different corpus; rebuild it.")
        with np.load(arrays_path) as data:
            arrays = {key: data[key] for key in data.files}
        text_index = _FieldIndex.from_arrays(arrays, "text", meta["text_vocab"])
        title_index = _FieldIndex.from_arrays(arrays, "title", meta["title_vocab"])
        return cls(paragraphs, text_index, title_index, meta["k1"], meta["b"], meta["remove_stopwords"],
                   meta["title_weight"])
