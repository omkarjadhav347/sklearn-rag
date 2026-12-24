"""Smoke tests for prompt building and citation validation (no API call)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import Chunk
from src.generator import build_prompt, extract_citations, validate_citations


def make_chunk():
    return Chunk(
        path="sklearn/linear_model/_stochastic_gradient.py",
        qualified_name="BaseSGD.fit", kind="method",
        start_line=400, end_line=600,
        signature="def fit(self, X, y)", docstring="Fit linear model.",
        source="def fit(self, X, y):\n    ...",
    )


def test_prompt_labels_chunks_with_citations():
    prompt = build_prompt("Where is SGDClassifier's loop?", [make_chunk()])
    assert "[sklearn/linear_model/_stochastic_gradient.py:400-600]" in prompt
    assert "BaseSGD.fit" in prompt
    assert "ONLY" in prompt


def test_extract_and_validate_citations():
    chunk = make_chunk()
    answer = ("The loop is in BaseSGD.fit "
              "[sklearn/linear_model/_stochastic_gradient.py:400-600], "
              "not in [sklearn/fake.py:1-2].")
    assert len(extract_citations(answer)) == 2
    check = validate_citations(answer, [chunk])
    assert len(check["valid"]) == 1
    assert check["hallucinated"] == ["sklearn/fake.py:1-2"]


def test_subrange_citation_inside_chunk_is_valid():
    chunk = make_chunk()  # lines 400-600
    answer = "Claim [sklearn/linear_model/_stochastic_gradient.py:450-460]."
    check = validate_citations(answer, [chunk])
    assert len(check["valid"]) == 1
    assert check["hallucinated"] == []


def test_combined_citations_are_split():
    chunk = make_chunk()
    answer = ("Claim [sklearn/linear_model/_stochastic_gradient.py:450-460, "
              "sklearn/linear_model/_stochastic_gradient.py:500-510].")
    check = validate_citations(answer, [chunk])
    assert len(check["cited"]) == 2
    assert len(check["valid"]) == 2
