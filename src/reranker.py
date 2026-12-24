"""Cross-encoder reranking of retrieval candidates.

Why a cross-encoder after embeddings? The embedding retriever encodes the
question and each chunk *separately* and compares vectors, which is fast
enough to search all 1,111 chunks but coarse. A cross-encoder reads the
question and one chunk *together* and scores how well that chunk answers
that question — far more precise, far too slow to run over the whole
corpus. So the standard two-stage design: embeddings pull a candidate
pool (top 20), the cross-encoder re-orders just that pool, we keep top 5.

This targets exactly our measured failure: embeddings already find the
right neighbourhood every time (lenient Recall@5 = 1.00) but put the exact
expected method in the top 5 only 55% of the time. That is an ordering
problem inside the neighbourhood, which is what reranking is for.

Model: Xenova/ms-marco-MiniLM-L-6-v2 via fastembed (ONNX, no PyTorch,
~80MB download on first run). It was trained on MS MARCO passage ranking,
not code — whether it transfers to code chunks is part of what the eval
measures. Judge it on strict Recall@5, like everything else.
"""

from __future__ import annotations

from fastembed.rerank.cross_encoder import TextCrossEncoder

from src.chunker import Chunk

DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


def rerank_text(chunk: Chunk, max_chars: int = 2000,
                text_mode: str = "full", aliases: list[str] | None = None) -> str:
    """Text the cross-encoder sees for a chunk.

    Qualified name + signature first (the strongest identity signal), then
    docstring, then source. Truncated because the model has a fixed
    context window and huge class chunks would otherwise dominate the
    input budget; the head of the chunk carries the most signal anyway.
    """
    parts = [chunk.qualified_name, chunk.signature]
    if aliases:
        from src.inheritance import alias_header
        parts.append(alias_header(aliases))
    if chunk.docstring:
        parts.append(chunk.docstring)
    if text_mode == "full":
        parts.append(chunk.source)
    elif text_mode != "signpost":
        raise ValueError(f"unknown text_mode: {text_mode}")
    return "\n".join(parts)[:max_chars]


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL,
                 max_chars: int = 2000, text_mode: str = "full",
                 alias_map: dict | None = None):
        self.model_name = model_name
        self.max_chars = max_chars
        self.text_mode = text_mode
        self.alias_map = alias_map or {}
        self.model = TextCrossEncoder(model_name=model_name)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        """Re-order candidates by cross-encoder score; return top k.

        The returned score is the cross-encoder's relevance score, not the
        retriever's — the two scales are unrelated, so never mix them.
        """
        if not candidates:
            return []
        texts = [rerank_text(c, self.max_chars, self.text_mode,
                             self.alias_map.get((c.path, c.qualified_name)))
                 for c, _ in candidates]
        scores = list(self.model.rerank(query, texts))
        ranked = sorted(
            ((chunk, float(score))
             for (chunk, _), score in zip(candidates, scores)),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranked[:k]
