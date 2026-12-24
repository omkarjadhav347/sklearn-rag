#!/usr/bin/env python3
"""Hybrid (TF-IDF + embeddings, RRF) evaluation on the 20 questions.

Same protocol as eval_baseline.py / eval_embeddings.py, and it re-scores both
single retrievers in the same run so the comparison table is apples-to-apples.
The number that decides whether fusion helped is strict Recall@5.

Examples (from the sklearn-rag-starter folder, venv active):
    python scripts\\eval_hybrid.py scikit-learn --keep-classes
    python scripts\\eval_hybrid.py scikit-learn --keep-classes --depth 50
    python scripts\\eval_hybrid.py scikit-learn --keep-classes --tfidf-weight 0.5
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.hybrid_retriever import HybridRetriever

EVAL_MODULES = ["ensemble", "linear_model", "preprocessing", "model_selection"]


def score(results, seed):
    wanted = {seed["expected_symbol"], *seed["acceptable_symbols"]}
    rank = next((i + 1 for i, (c, _) in enumerate(results)
                 if c.qualified_name in wanted), None)
    strict = any(c.qualified_name == seed["expected_symbol"] for c, _ in results)
    return rank, strict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="path to the scikit-learn clone")
    parser.add_argument("--keep-classes", action="store_true",
                        help="keep huge class chunks (default: drop them)")
    parser.add_argument("--class-signpost", action="store_true",
                        help="embed class chunks as signature+docstring only")
    parser.add_argument("--no-docstrings", action="store_true")
    parser.add_argument("--depth", type=int, default=20,
                        help="candidates pulled from each retriever before fusion")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--tfidf-weight", type=float, default=1.0)
    parser.add_argument("--embedding-weight", type=float, default=1.0)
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
    print(f"{len(chunks)} chunks indexed "
          f"({'with' if args.keep_classes else 'without'} class chunks)")
    print(f"fusion: RRF k={args.rrf_k}, depth={args.depth}, "
          f"tfidf_weight={args.tfidf_weight}, "
          f"embedding_weight={args.embedding_weight}")

    hybrid = HybridRetriever(
        chunks,
        include_docstring=not args.no_docstrings,
        class_signpost=args.class_signpost,
        depth=args.depth,
        rrf_k=args.rrf_k,
        tfidf_weight=args.tfidf_weight,
        embedding_weight=args.embedding_weight,
    )
    seeds = [json.loads(line) for line in
             open(Path(__file__).parent.parent / "eval" / "seed_questions.jsonl")]

    # name -> [lenient hits, strict hits, reciprocal rank sum]
    totals = {"TF-IDF": [0, 0, 0.0], "Embeddings": [0, 0, 0.0],
              "Hybrid RRF": [0, 0, 0.0]}
    for seed in seeds:
        wanted = {seed["expected_symbol"], *seed["acceptable_symbols"]}
        runs = {
            "TF-IDF": hybrid.tfidf.search(seed["question"], k=args.k),
            "Embeddings": hybrid.embeddings.search(seed["question"], k=args.k),
            "Hybrid RRF": hybrid.search(seed["question"], k=args.k),
        }
        for name, results in runs.items():
            rank, strict = score(results, seed)
            totals[name][0] += rank is not None
            totals[name][1] += strict
            totals[name][2] += 1.0 / rank if rank else 0.0

        results = runs["Hybrid RRF"]
        rank, strict = score(results, seed)
        print(f"\n{seed['id']}: {seed['question']}")
        print(f"  expected: {seed['expected_symbol']}  "
              f"-> {'strict hit' if strict else 'strict MISS'}"
              f"{', lenient rank ' + str(rank) if rank else ', lenient MISS'}")
        for c, fused_score in results:
            mark = "*" if c.qualified_name in wanted else " "
            print(f"  {mark} {fused_score:.4f}  {c.qualified_name}  {c.citation}")

    print(f"\n{'Retriever':<14} {'Lenient R@' + str(args.k):<12} "
          f"{'Strict R@' + str(args.k):<12} MRR")
    for name, (hits, strict_hits, rr_sum) in totals.items():
        print(f"{name:<14} {hits}/{len(seeds)} = {hits / len(seeds):.2f}   "
              f"{strict_hits}/{len(seeds)} = {strict_hits / len(seeds):.2f}   "
              f"{rr_sum / len(seeds):.3f}")


if __name__ == "__main__":
    main()
