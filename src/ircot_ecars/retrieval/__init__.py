"""Retrievers: BM25, dense (FAISS), hybrid fusion and cross-encoder reranking."""

from ircot_ecars.retrieval.base import RetrievedDoc, Retriever

__all__ = ["RetrievedDoc", "Retriever"]
