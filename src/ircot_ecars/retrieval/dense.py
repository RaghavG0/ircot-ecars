"""Dense retrieval with sentence embeddings and a FAISS inner-product index.

Embeddings are L2-normalised, so inner product equals cosine similarity.
``HashingEncoder`` is a deterministic, download-free encoder (hashed word
uni/bigrams). It is *not* semantic; it exists for tests and offline smoke runs.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.retrieval.base import RetrievalError, RetrievedDoc, tokenize


class Encoder(Protocol):
    name: str
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 array of shape (len(texts), dim), L2-normalised rows."""
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEncoder:
    """Feature-hashing bag of uni- and bigrams. Deterministic across runs and machines."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
            for feat in features:
                h = zlib.crc32(feat.encode("utf-8"))
                out[row, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return _normalise(out)


class SentenceTransformerEncoder:
    """Wrapper around ``sentence_transformers.SentenceTransformer`` (imported lazily)."""

    def __init__(self, model_name: str, batch_size: int = 64, device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError("Dense retrieval needs `pip install sentence-transformers`.") from exc
        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name
        self.batch_size = batch_size
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise RetrievalError(f"Could not determine embedding size of {model_name}")
        self.dim = int(dim)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(list(texts), batch_size=self.batch_size, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=len(texts) > 1000)
        return _normalise(vectors)


def paragraph_to_passage(paragraph: Paragraph) -> str:
    return f"{paragraph.title}. {paragraph.text}"


class _FlatIndex:
    """Exact inner-product search. Uses FAISS when installed, numpy otherwise."""

    def __init__(self, vectors: np.ndarray) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._faiss: Any = None
        try:
            import faiss

            self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
            self._faiss.add(self.vectors)
        except ImportError:  # faiss is optional (the `local` extra)
            self._faiss = None

    @property
    def uses_faiss(self) -> bool:
        return self._faiss is not None

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        k = min(k, self.vectors.shape[0])
        if self._faiss is not None:
            scores, ids = self._faiss.search(query.reshape(1, -1).astype(np.float32), k)
            return scores[0], ids[0]
        sims = self.vectors @ query.astype(np.float32)
        ids = np.argsort(-sims, kind="stable")[:k]
        return sims[ids], ids


class DenseRetriever:
    name = "dense"

    def __init__(self, paragraphs: Sequence[Paragraph], encoder: Encoder, vectors: np.ndarray) -> None:
        if vectors.shape[0] != len(paragraphs):
            raise RetrievalError("Number of vectors does not match number of paragraphs")
        if vectors.shape[0] and vectors.shape[1] != encoder.dim:
            raise RetrievalError(f"Index dimension {vectors.shape[1]} != encoder dimension {encoder.dim}")
        self.paragraphs = list(paragraphs)
        self.encoder = encoder
        self.index = _FlatIndex(vectors) if len(paragraphs) else None

    @classmethod
    def build(cls, paragraphs: Sequence[Paragraph], encoder: Encoder) -> DenseRetriever:
        vectors = encoder.encode([paragraph_to_passage(p) for p in paragraphs]) if paragraphs else \
            np.zeros((0, encoder.dim), dtype=np.float32)
        return cls(paragraphs, encoder, vectors)

    def retrieve(self, query: str, k: int) -> list[RetrievedDoc]:
        if k <= 0 or not query.strip() or self.index is None:
            return []
        query_vec = self.encoder.encode([query])[0]
        scores, ids = self.index.search(query_vec, k)
        return [RetrievedDoc(self.paragraphs[int(i)], float(s), rank, self.name)
                for rank, (s, i) in enumerate(zip(scores, ids, strict=True)) if i >= 0]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        assert self.index is not None, "cannot save an empty index"
        np.save(directory / "dense_vectors.npy", self.index.vectors)
        meta = {"encoder": self.encoder.name, "dim": self.encoder.dim, "pids": [p.pid for p in self.paragraphs]}
        (directory / "dense_meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory: str | Path, paragraphs: Sequence[Paragraph], encoder: Encoder) -> DenseRetriever:
        directory = Path(directory)
        meta_path = directory / "dense_meta.json"
        if not meta_path.is_file():
            raise RetrievalError(f"No dense index in {directory}. Run scripts/build_index.py --method dense.")
        meta = json.loads(meta_path.read_text())
        if meta["encoder"] != encoder.name:
            raise RetrievalError(f"Dense index was built with {meta['encoder']}, not {encoder.name}; rebuild it.")
        if meta["pids"] != [p.pid for p in paragraphs]:
            raise RetrievalError("Dense index was built for a different corpus; rebuild it.")
        vectors = np.load(directory / "dense_vectors.npy")
        return cls(paragraphs, encoder, vectors)
