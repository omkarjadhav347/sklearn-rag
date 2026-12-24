"""Smoke tests for parent_context_text (no model download needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import Chunk
from src.embedding_retriever import parent_context_text


def make_chunk(**overrides):
    fields = dict(
        path="sklearn/linear_model/_ridge.py",
        qualified_name="Ridge.fit",
        kind="method",
        start_line=1160,
        end_line=1290,
        signature="def fit(self, X, y, sample_weight=None)",
        docstring="Fit Ridge regression model.",
        source="def fit(self, X, y):\n    ...",
    )
    fields.update(overrides)
    return Chunk(**fields)


def parents():
    parent = make_chunk(
        qualified_name="Ridge", kind="class", start_line=1040, end_line=1290,
        signature="class Ridge(_BaseRidge, RegressorMixin)",
        docstring="Linear least squares with L2 regularization.",
        source="class Ridge:\n    ...",
    )
    return {(parent.path, parent.qualified_name): parent}


def test_method_gets_parent_context():
    text = parent_context_text(make_chunk(), parents(), "BASE")
    assert text.startswith("Parent class: Ridge")
    assert "L2 regularization" in text
    assert text.endswith("BASE")


def test_class_chunk_unchanged():
    chunk = make_chunk(qualified_name="Ridge", kind="class")
    assert parent_context_text(chunk, parents(), "BASE") == "BASE"


def test_missing_parent_unchanged():
    assert parent_context_text(make_chunk(), {}, "BASE") == "BASE"
