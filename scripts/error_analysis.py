#!/usr/bin/env python3
"""Error analysis: why do the strict misses miss?

For every eval question, trace the expected symbol through the pipeline:
  1. Where does it rank in the embedding top-20 candidate pool?
  2. Where does signpost reranking move it?
  3. What sits above it in the final top 5?

That splits strict misses into three very different failures:
  - NOT IN POOL: embeddings never surfaced it; reranking cannot fix this.
    Fix direction: better embeddings / chunking / query rewriting.
  - RERANKED DOWN: it was in the pool but the cross-encoder pushed it
    below rank 5. Fix direction: rerank text, model, or pool depth.
  - CLASS HOGGING: a parent class chunk (acceptable, lenient hit) takes
    the slot the exact method needed. Fix direction: dedupe class vs
    method, or demote class chunks when a method from the same class is
    also retrieved.

Examples (from the sklearn-rag-starter folder, venv active):
    python scripts\\error_analysis.py scikit-learn --keep-classes
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.embedding_retriever import EmbeddingRetriever
from src.reranker import CrossEncoderReranker

EVAL_MODULES = ["ensemble", "linear_model", "preprocessing", "model_selection"]


def rank_of(results, symbol):
    return next((i + 1 for i, (c, _) in enumerate(results)
                 if c.qualified_name == symbol), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="path to the scikit-learn clone")
    parser.add_argument("--keep-classes", action="store_true",
                        help="keep huge class chunks (default: drop them)")
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    repo = Path(args.repo)
    chunks = []
    for module in EVAL_MODULES:
        module_chunks = chunk_tree(repo / "sklearn" / module)
        for c in module_chunks:
            c.path = f"sklearn/{module}/{c.path}"
        chunks.extend(module_chunks)
    if not args.keep_classes:
        chunks = [c for c in chunks if c.kind != "class"]
    print(f"{len(chunks)} chunks indexed, pool depth={args.depth}")

    embeddings = EmbeddingRetriever(chunks)
    reranker = CrossEncoderReranker(text_mode="signpost")
    seeds = [json.loads(line) for line in
             open(Path(__file__).parent.parent / "eval" / "seed_questions.jsonl")]

    misses = []
    for seed in seeds:
        pool = embeddings.search(seed["question"], k=args.depth)
        reranked = reranker.rerank(seed["question"], pool, k=args.depth)
        emb_rank = rank_of(pool, seed["expected_symbol"])
        rerank_rank = rank_of(reranked, seed["expected_symbol"])
        if rerank_rank is not None and rerank_rank <= args.k:
            continue  # strict hit, not an error to analyse
        top = reranked[:args.k]
        class_hogs = [c.qualified_name for c, _ in top if c.kind == "class"]
        if emb_rank is None:
            category = "NOT IN POOL"
        elif class_hogs:
            category = "CLASS HOGGING?"
        else:
            category = "RERANKED DOWN"
        misses.append((seed, emb_rank, rerank_rank, category, top))

    print(f"\n{len(misses)} strict misses out of {len(seeds)} questions\n")
    for seed, emb_rank, rerank_rank, category, top in misses:
        print(f"{seed['id']}: {seed['question']}")
        print(f"  expected: {seed['expected_symbol']}")
        print(f"  embedding pool rank: {emb_rank or 'not in top ' + str(args.depth)}"
              f"  ->  reranked rank: {rerank_rank or 'n/a'}"
              f"  [{category}]")
        wanted = {seed["expected_symbol"], *seed["acceptable_symbols"]}
        for i, (c, score) in enumerate(top, start=1):
            mark = "*" if c.qualified_name in wanted else " "
            print(f"   {i}. {mark} {score:.4f}  {c.qualified_name}"
                  f"  ({c.kind})  {c.citation}")
        print()

    from collections import Counter
    counts = Counter(category for *_, category, _top in
                     [(s, e, r, cat, t) for s, e, r, cat, t in misses])
    print("Miss categories:", dict(counts))


if __name__ == "__main__":
    main()
