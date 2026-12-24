#!/usr/bin/env python3
"""Experiment: method-boost post-rerank adjustment.

Error analysis: strict misses are almost all `fit` methods losing to
their own class chunk (lenient 1.00, strict 0.72). Hypothesis: a small
score bonus for method chunks (qualified name contains a dot) whose
class name appears in the question, plus a small penalty for bare
class chunks, lifts the exact method into the top 5 without hurting
questions whose answer really is a class/function.

Sweeps bonus values and reports strict/lenient/MRR for each, so the
chosen value is evidence-based, not tuned by vibes.

    python scripts\\eval_method_boost.py scikit-learn
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.embedding_retriever import EmbeddingRetriever
from src.inheritance import build_alias_map
from src.reranker import CrossEncoderReranker

EVAL_MODULES = ["ensemble", "linear_model", "preprocessing", "model_selection"]


def load_chunks(repo: Path):
    chunks = []
    for module in EVAL_MODULES:
        module_chunks = chunk_tree(repo / "sklearn" / module)
        for c in module_chunks:
            c.path = f"sklearn/{module}/{c.path}"
        chunks.extend(module_chunks)
    return chunks


def metrics(rankings, questions):
    strict = lenient = 0
    rr = 0.0
    for ranked, q in zip(rankings, questions):
        names = [c.qualified_name for c in ranked[:5]]
        if q["expected_symbol"] in names:
            strict += 1
            rr += 1.0 / (names.index(q["expected_symbol"]) + 1)
        if q["expected_symbol"] in names or any(
                a in names for a in q["acceptable_symbols"]):
            lenient += 1
    n = len(questions)
    return strict / n, lenient / n, rr / n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("--questions", default="questions_expanded.jsonl")
    args = parser.parse_args()

    chunks = load_chunks(Path(args.repo))
    print(f"{len(chunks)} chunks indexed")
    alias_map = build_alias_map(chunks)
    embeddings = EmbeddingRetriever(chunks, inheritance_aliases=True)
    reranker = CrossEncoderReranker(text_mode="signpost", alias_map=alias_map)

    qpath = Path(__file__).resolve().parent.parent / "eval" / args.questions
    questions = [json.loads(line) for line in qpath.read_text().splitlines()
                 if line.strip()]

    # Cache reranked pools once; sweep adjustments on top.
    pools = []
    for q in questions:
        pool = embeddings.search(q["question"], k=20)
        pools.append(reranker.rerank(q["question"], pool, k=20))

    def adjusted(bonus: float, penalty: float):
        rankings = []
        for (pool, q) in zip(pools, questions):
            scored = []
            for chunk, score in pool:
                s = score
                if "." in chunk.qualified_name:
                    class_name = chunk.qualified_name.split(".")[0]
                    # bonus only when the method's class (or an alias
                    # class) is named in the question
                    aliases = alias_map.get(chunk.qualified_name, [])
                    names = [class_name] + [a.split(".")[0] for a in aliases]
                    if any(re.search(rf"\b{re.escape(n)}\b", q["question"])
                           for n in names):
                        s += bonus
                else:
                    s -= penalty
                scored.append((chunk, s))
            scored.sort(key=lambda x: -x[1])
            rankings.append([c for c, _ in scored])
        return rankings

    print(f"\n{'bonus':>6} {'penalty':>8} {'strict':>7} {'lenient':>8} {'MRR':>6}")
    for bonus in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        for penalty in (0.0, 0.5):
            if bonus == 0.0 and penalty != 0.0:
                continue
            s, l, m = metrics(adjusted(bonus, penalty), questions)
            print(f"{bonus:>6.1f} {penalty:>8.1f} {s:>7.2f} {l:>8.2f} {m:>6.3f}")


if __name__ == "__main__":
    main()
