"""Embedding retriever using fastembed (ONNX, no PyTorch needed).

Default model: BAAI/bge-small-en-v1.5 (384-dim, ~130MB download on first run).
Embeddings are cached to a .npz file keyed by chunk citation + text hash, so
re-runs only embed new/changed chunks.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from src.chunker import Chunk
from src.inheritance import alias_header, build_alias_map

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def parent_context_text(chunk: Chunk, parents: dict, base_text: str) -> str:
    """Prepend parent-class context to a method's embedding text.

    Error analysis (22 Dec 2026): every strict miss was a fit method whose
    own text is generic, while the parent class chunk matched the
    question's language. Giving the method chunk its parent class name,
    signature and docstring head connects it to the names users ask about.
    """
    if chunk.kind != "method" or "." not in chunk.qualified_name:
        return base_text
    parent_name = chunk.qualified_name.rsplit(".", 1)[0]
    parent = parents.get((chunk.path, parent_name))
    if parent is None:
        return base_text
    header = f"Parent class: {parent.qualified_name}\n{parent.signature}"
    if parent.docstring:
        header += f"\n{parent.docstring[:500]}"
    return f"{header}\n---\n{base_text}"


def _key(chunk: Chunk, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{chunk.citation}#{digest}"


class EmbeddingRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = DEFAULT_MODEL,
        include_docstring: bool = True,
        class_signpost: bool = False,
        parent_context: bool = False,
        inheritance_aliases: bool = False,
        cache_path: str | Path = "index/embeddings.npz",
        max_chars: int = 4000,
    ):
        self.chunks = chunks
        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name)
        parents = {(c.path, c.qualified_name): c for c in chunks
                   if c.kind == "class"}
        alias_map = build_alias_map(chunks) if inheritance_aliases else {}
        texts = []
        for c in chunks:
            text = c.embedding_text(include_docstring, class_signpost)
            if parent_context:
                text = parent_context_text(c, parents, text)
            aliases = alias_map.get((c.path, c.qualified_name))
            if aliases:
                text = f"{alias_header(aliases)}\n---\n{text}"
            texts.append(text[:max_chars])
        keys = [_key(c, t) for c, t in zip(chunks, texts)]
        self.embeddings = self._embed_with_cache(texts, keys, Path(cache_path))

    def _embed_with_cache(self, texts, keys, cache_path: Path) -> np.ndarray:
        cached: dict[str, np.ndarray] = {}
        if cache_path.exists():
            data = np.load(cache_path, allow_pickle=False)
            if str(data["model"]) == self.model_name:
                cached = {k: v for k, v in zip(data["keys"], data["vectors"])}
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            print(f"embedding {len(missing)} new chunks "
                  f"({len(keys) - len(missing)} from cache)...")
            vectors = list(self.model.embed([texts[i] for i in missing]))
            for i, vec in zip(missing, vectors):
                cached[keys[i]] = np.asarray(vec, dtype=np.float32)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_path,
                keys=np.array(list(cached.keys())),
                vectors=np.stack(list(cached.values())),
                model=np.array(self.model_name),
            )
        matrix = np.stack([cached[k] for k in keys]).astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-9)

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        qvec = np.asarray(next(iter(self.model.embed([query]))), dtype=np.float32)
        qvec = qvec / max(np.linalg.norm(qvec), 1e-9)
        scores = self.embeddings @ qvec
        top = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top]
