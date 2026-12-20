"""Build or load the retriever described by a :class:`RetrievalConfig`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.retrieval.base import RetrievalError, Retriever
from ircot_ecars.retrieval.bm25 import BM25Retriever
from ircot_ecars.retrieval.dense import DenseRetriever, Encoder, HashingEncoder, SentenceTransformerEncoder
from ircot_ecars.retrieval.hybrid import HybridRetriever
from ircot_ecars.retrieval.reranker import CrossEncoderScorer, PairScorer, RerankingRetriever
from ircot_ecars.utils.config import RetrievalConfig
from ircot_ecars.utils.logging import get_logger

logger = get_logger(__name__)


def make_encoder(config: RetrievalConfig) -> Encoder:
    name = config.dense.model_name
    if name.startswith("hashing"):
        dim = int(name.split("-")[1]) if "-" in name else 256
        return HashingEncoder(dim)
    return SentenceTransformerEncoder(name, config.dense.batch_size, config.dense.device)


def _bm25(config: RetrievalConfig, paragraphs: Sequence[Paragraph], index_dir: Path | None) -> BM25Retriever:
    if index_dir is not None and (index_dir / "bm25_meta.json").is_file():
        return BM25Retriever.load(index_dir, paragraphs)
    logger.info("Building BM25 index over %d paragraphs", len(paragraphs))
    retriever = BM25Retriever.build(paragraphs, config.bm25.k1, config.bm25.b, config.bm25.remove_stopwords)
    if index_dir is not None:
        retriever.save(index_dir)
    return retriever


def _dense(config: RetrievalConfig, paragraphs: Sequence[Paragraph], index_dir: Path | None,
           encoder: Encoder | None) -> DenseRetriever:
    encoder = encoder or make_encoder(config)
    if index_dir is not None and (index_dir / "dense_meta.json").is_file():
        try:
            return DenseRetriever.load(index_dir, paragraphs, encoder)
        except RetrievalError as exc:
            logger.warning("%s Rebuilding.", exc)
    logger.info("Encoding %d paragraphs with %s", len(paragraphs), encoder.name)
    retriever = DenseRetriever.build(paragraphs, encoder)
    if index_dir is not None:
        retriever.save(index_dir)
    return retriever


def build_retriever(config: RetrievalConfig, paragraphs: Sequence[Paragraph], index_dir: str | Path | None = None,
                    encoder: Encoder | None = None, scorer: PairScorer | None = None) -> Retriever:
    """Return the configured retriever, loading a saved index from ``index_dir`` when one matches."""
    if not paragraphs:
        raise RetrievalError("Cannot build a retriever over an empty corpus")
    directory = Path(index_dir) if index_dir is not None else None
    retriever: Retriever
    if config.method == "bm25":
        retriever = _bm25(config, paragraphs, directory)
    elif config.method == "dense":
        retriever = _dense(config, paragraphs, directory, encoder)
    else:
        retriever = HybridRetriever(_bm25(config, paragraphs, directory),
                                    _dense(config, paragraphs, directory, encoder),
                                    config.hybrid.fusion, config.hybrid.rrf_k, config.hybrid.bm25_weight,
                                    config.hybrid.candidates_per_retriever)
    if config.reranker.enabled:
        scorer = scorer or CrossEncoderScorer(config.reranker.model_name, config.reranker.batch_size)
        retriever = RerankingRetriever(retriever, scorer, config.reranker.candidates)
    return retriever
