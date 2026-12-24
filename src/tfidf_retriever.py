"""A dependency-free TF-IDF baseline retriever.

This is the baseline embeddings have to beat. For code search TF-IDF is
surprisingly strong, because questions often contain the exact symbol names
that appear in the right chunk. Identifier-aware tokenisation splits
camelCase and snake_case so "RandomForestClassifier" matches "random",
"forest", and "classifier" as well as the full name.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from src.chunker import Chunk

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _WORD.findall(text):
        lowered = word.lower()
        tokens.append(lowered)
        for part in lowered.split("_"):
            if part and part != lowered:
                tokens.append(part)
        for part in _CAMEL.split(word):
            part = part.lower()
            if part and part != lowered:
                tokens.append(part)
    return tokens


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk], include_docstring: bool = True,
                 class_signpost: bool = False):
        self.chunks = chunks
        docs = [tokenize(c.embedding_text(include_docstring, class_signpost)) for c in chunks]
        n = len(docs)
        df = Counter()
        for doc in docs:
            df.update(set(doc))
        self.idf = {t: math.log((n + 1) / (count + 1)) + 1.0 for t, count in df.items()}
        self.vectors = [self._vectorize(doc) for doc in docs]

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vec = {
            t: (1.0 + math.log(c)) * self.idf.get(t, 0.0)
            for t, c in counts.items()
            if t in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        qvec = self._vectorize(tokenize(query))
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            # Iterate over the smaller vector for speed.
            if len(qvec) < len(vec):
                score = sum(w * vec.get(t, 0.0) for t, w in qvec.items())
            else:
                score = sum(w * qvec.get(t, 0.0) for t, w in vec.items())
            scored.append((chunk, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]
