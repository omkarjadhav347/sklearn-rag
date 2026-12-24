"""Hybrid retrieval: reciprocal rank fusion (RRF) of TF-IDF + embeddings.

Why RRF instead of adding scores? TF-IDF cosine and embedding cosine live on
different scales, so a weighted sum needs calibration. RRF only uses each
retriever's *ranking*: a chunk at rank r contributes weight / (rrf_k + r).
Chunks both retrievers like rise; a chunk only one retriever loves can still
surface. That complementarity is the whole hypothesis: TF-IDF catches exact
symbol names, embeddings catch meaning.

Judge this on strict Recall@5 (expected symbol only). Lenient Recall@5 is
already 1.00 for embeddings alone, so it cannot show whether fusion helped.
"""

from __future__ import annotations

from src.chunker import Chunk
from src.embedding_retriever import EmbeddingRetriever
from src.tfidf_retriever import TfidfRetriever


def _key(chunk: Chunk) -> str:
    return f"{chunk.citation}::{chunk.qualified_name}"


def rrf_fuse(
    ranked_lists: list[list[tuple[Chunk, float]]],
    weights: list[float],
    rrf_k: int = 60,
    k: int = 5,
) -> list[tuple[Chunk, float]]:
    """Fuse ranked lists by reciprocal rank; original scores are ignored."""
    fused: dict[str, tuple[Chunk, float]] = {}
    for results, weight in zip(ranked_lists, weights):
        for rank, (chunk, _score) in enumerate(results, start=1):
            key = _key(chunk)
            contribution = weight / (rrf_k + rank)
            if key in fused:
                fused[key] = (chunk, fused[key][1] + contribution)
            else:
                fused[key] = (chunk, contribution)
    ranked = sorted(fused.values(), key=lambda pair: pair[1], reverse=True)
    return ranked[:k]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        include_docstring: bool = True,
        class_signpost: bool = False,
        depth: int = 20,
        rrf_k: int = 60,
        tfidf_weight: float = 1.0,
        embedding_weight: float = 1.0,
    ):
        self.chunks = chunks
        self.depth = depth
        self.rrf_k = rrf_k
        self.tfidf_weight = tfidf_weight
        self.embedding_weight = embedding_weight
        self.tfidf = TfidfRetriever(
            chunks, include_docstring=include_docstring,
            class_signpost=class_signpost,
        )
        self.embeddings = EmbeddingRetriever(
            chunks, include_docstring=include_docstring,
            class_signpost=class_signpost,
        )

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        return rrf_fuse(
            [
                self.tfidf.search(query, k=self.depth),
                self.embeddings.search(query, k=self.depth),
            ],
            weights=[self.tfidf_weight, self.embedding_weight],
            rrf_k=self.rrf_k,
            k=k,
        )
