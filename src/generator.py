"""Cited answer generation with the Gemini API (free tier).

Design rules for trustworthy RAG answers:
  1. The model sees ONLY the retrieved chunks, each labelled with its
     citation (path:start-end) and qualified name.
  2. The prompt requires a citation after every factual claim, in the
     exact format [path:start-end], copied from the chunk labels.
  3. If the chunks do not answer the question, the model must say so
     instead of filling gaps from memory.
  4. After generation, citations are extracted and validated against the
     retrieved set — a citation pointing at a chunk we never retrieved
     is a hallucinated citation and gets flagged.

The API key is read from the GEMINI_API_KEY environment variable and is
never hard-coded or logged. Get a free key at https://aistudio.google.com/apikey
Model defaults to gemini-3.5-flash-lite (free tier); override
with GEMINI_MODEL. Uses only the standard library (urllib) — no SDK.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import time
import urllib.request

from src.chunker import Chunk

DEFAULT_MODEL = "gemini-3.5-flash-lite"
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_CITATION_RE = re.compile(r"\[([^\[\]]+:\d+-\d+)\]")

SYSTEM_PROMPT = """You answer questions about the scikit-learn codebase using ONLY the code chunks provided.

Rules:
- Every factual claim must end with a citation in the exact format [path:start-end], copied exactly from a chunk label below. Put one citation per pair of brackets; never combine two citations in one bracket.
- Only cite chunks that were provided. Never invent a citation.
- If the provided chunks do not contain the answer, say "The retrieved code does not answer this." and explain what is missing.
- Be concise and specific: name the exact class/method and file where the logic lives.
- Do not use knowledge from outside the provided chunks."""


def build_prompt(question: str, chunks: list[Chunk],
                 max_chars_per_chunk: int = 20000) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"--- Chunk [{chunk.citation}] {chunk.qualified_name} ---\n"
            f"{chunk.source[:max_chars_per_chunk]}"
        )
    return (
        f"{SYSTEM_PROMPT}\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {question}\n\nAnswer with citations:"
    )


def extract_citations(answer: str) -> list[str]:
    """Extract citations, splitting combined brackets.

    Models sometimes write [file.py:1-2, file.py:3-4] despite being told
    not to; each part is a real citation and should be judged on its own.
    """
    citations = []
    for bracket in _CITATION_RE.findall(answer):
        for part in bracket.split(","):
            part = part.strip().replace("\\", "/")
            if re.search(r":\d+-\d+$", part):
                citations.append(part)
    return citations


def _citation_is_valid(citation: str, chunks: list[Chunk]) -> bool:
    """A citation is valid if it names a retrieved chunk exactly, or a
    sub-range inside one (models naturally cite the exact lines for a
    claim, e.g. [file.py:2939-2940] inside chunk [file.py:2753-2946])."""
    path, _, span = citation.rpartition(":")
    try:
        start, end = (int(x) for x in span.split("-", 1))
    except ValueError:
        return False
    return any(
        c.path.replace("\\", "/") == path
        and c.start_line <= start and end <= c.end_line
        for c in chunks
    )


def validate_citations(answer: str, chunks: list[Chunk]) -> dict:
    """Check every citation in the answer points inside a retrieved chunk."""
    cited = extract_citations(answer)
    return {
        "cited": cited,
        "valid": [c for c in cited if _citation_is_valid(c, chunks)],
        "hallucinated": [c for c in cited if not _citation_is_valid(c, chunks)],
        "retrieved": sorted(c.citation for c in chunks),
    }


def generate_answer(question: str, chunks: list[Chunk],
                    model: str | None = None,
                    api_key: str | None = None,
                    timeout: int = 60) -> str:
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Get a free key at "
            "https://aistudio.google.com/apikey and set it in your "
            "environment (never commit it to git)."
        )
    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    prompt = build_prompt(question, chunks)
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{API_BASE}/{model}:generateContent",
        data=payload,
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    # Free-tier models return 429 (rate limit) and 503 (overloaded)
    # transiently; retry with backoff before giving up.
    last_error = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            last_error = RuntimeError(f"Gemini API error {exc.code}: {body}")
            if exc.code not in (429, 503) or attempt == 3:
                raise last_error from exc
            time.sleep(5 * (attempt + 1))
    else:  # pragma: no cover
        raise last_error
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts).strip()
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected Gemini response: {str(data)[:500]}") from exc
