"""Faithfulness audit: does each cited chunk support its claim?

Citation validity (src/generator.py) only proves a citation points inside
a retrieved chunk. It cannot prove the cited lines actually support the
sentence they are attached to. This module prepares that check honestly:

  1. Split each answer into claim-sized sentences.
  2. Pair every claim with the citation(s) inside it.
  3. Flag claims with no citation at all.
  4. For cited claims, check whether the code identifiers named in the
     claim (snake_case, CamelCase, dotted names) actually appear in the
     cited lines. This is a cheap tripwire, NOT a verdict: a claim can
     name an identifier that appears in the chunk and still misdescribe
     what the code does, and a correct claim can paraphrase. Flagged
     claims are the ones to read first; the final supported / unsupported
     call is a human one, recorded in the review sheet the script writes.

No API calls and no LLM judge: an unvalidated judge would just move the
trust problem one step sideways.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.generator import extract_citations

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z`*])")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
# Words that look like identifiers but carry no code meaning.
_STOP = {"The", "This", "That", "When", "Where", "How", "For", "With",
         "If", "It", "In", "On", "By", "To", "A", "An", "And", "Or"}


def split_claims(answer: str) -> list[str]:
    """Split an answer into claim sentences, keeping citations attached."""
    claims = []
    for line in answer.splitlines():
        line = line.strip().lstrip("-*0123456789. ").strip()
        if not line:
            continue
        for sentence in _SENTENCE_SPLIT.split(line):
            sentence = sentence.strip()
            # Skip fragments too short to be a factual claim.
            if len(sentence.split()) >= 4:
                claims.append(sentence)
    return claims


def claim_identifiers(claim: str) -> list[str]:
    """Code-like names in a claim: snake_case, CamelCase or dotted."""
    # Remove citations first so file paths don't count as identifiers.
    text = re.sub(r"\[[^\]]+:\d+-\d+\]", "", claim)
    found = []
    for token in _IDENTIFIER.findall(text):
        if token in _STOP:
            continue
        if "_" in token or "." in token or re.search(r"[a-z][A-Z]", token):
            if token not in found:
                found.append(token)
    return found


def cited_lines(repo: Path, citation: str) -> str:
    """Return the source text a citation points at ('' if unreadable)."""
    path, _, span = citation.rpartition(":")
    try:
        start, end = (int(x) for x in span.split("-", 1))
        lines = (repo / path).read_text(encoding="utf-8",
                                         errors="replace").splitlines()
    except (ValueError, OSError):
        return ""
    return "\n".join(lines[max(start - 1, 0):end])


def audit_record(record: dict, repo: Path) -> dict:
    """Audit one generation_answers.jsonl record."""
    claims = []
    for claim in split_claims(record["answer"]):
        citations = extract_citations(claim)
        identifiers = claim_identifiers(claim)
        evidence = "\n".join(cited_lines(repo, c) for c in citations)
        supported_ids = [i for i in identifiers
                         if i.split(".")[-1] in evidence]
        if not citations:
            flag = "uncited"
        elif identifiers and not supported_ids:
            flag = "no-identifier-in-cited-lines"
        else:
            flag = ""
        claims.append({
            "claim": claim,
            "citations": citations,
            "identifiers": identifiers,
            "supported_identifiers": supported_ids,
            "flag": flag,
        })
    return {"id": record["id"], "question": record["question"],
            "refused": record.get("refused", False), "claims": claims}


def summarise(audits: list[dict]) -> dict:
    answered = [a for a in audits if not a["refused"]]
    claims = [c for a in answered for c in a["claims"]]
    cited = [c for c in claims if c["citations"]]
    checkable = [c for c in cited if c["identifiers"]]
    return {
        "answered": len(answered),
        "claims": len(claims),
        "cited_claims": len(cited),
        "uncited_claims": len(claims) - len(cited),
        "checkable_claims": len(checkable),
        "identifier_supported": sum(
            1 for c in checkable if c["supported_identifiers"]),
        "flagged": [c for c in claims if c["flag"]],
    }
