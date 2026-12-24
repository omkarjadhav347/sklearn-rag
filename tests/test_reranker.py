"""Smoke tests for rerank_text (no model download needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import Chunk
from src.reranker import rerank_text


def make_chunk(**overrides):
    fields = dict(
        path="sklearn/ensemble/_forest.py",
        qualified_name="BaseForest.fit",
        kind="method",
        start_line=289,
        end_line=478,
        signature="def fit(self, X, y, sample_weight=None)",
        docstring="Build a forest of trees from the training set.",
        source="def fit(self, X, y, sample_weight=None):\n    ...",
    )
    fields.update(overrides)
    return Chunk(**fields)


def test_rerank_text_leads_with_identity():
    text = rerank_text(make_chunk())
    assert text.startswith("BaseForest.fit\ndef fit(self, X, y")
    assert "Build a forest" in text


def test_rerank_text_truncates_long_chunks():
    text = rerank_text(make_chunk(source="x" * 10000), max_chars=500)
    assert len(text) == 500


def test_rerank_text_without_docstring():
    text = rerank_text(make_chunk(docstring=""))
    assert "Build a forest" not in text
    assert text.startswith("BaseForest.fit")


def test_rerank_text_signpost_excludes_source():
    text = rerank_text(make_chunk(source="SECRET_SOURCE"), text_mode="signpost")
    assert "SECRET_SOURCE" not in text
    assert "Build a forest" in text
