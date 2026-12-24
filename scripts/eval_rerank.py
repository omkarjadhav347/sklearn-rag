#!/usr/bin/env python3
"""Cross-encoder reranking evaluation on the 20 questions.

Three runs in one pass, same protocol as the earlier evals:
  1. Embeddings alone (top 5)             -- the current champion, strict 0.55
  2. Embeddings top 20 -> rerank -> top 5 -- the hypothesis under test
  3. Hybrid RRF top 20 -> rerank -> top 5 -- does reranking rescue fusion?

The number that decides it is strict Recall@5 (expected symbol only).
Lenient recall is already 1.00 and cannot show improvement.

Examples (from the sklearn-rag-starter folder, venv active):
    python scripts\\eval_rerank.py scikit-learn --keep-classes
    python scripts\\eval_rerank.py scikit-learn --keep-classes --depth 50
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.hybrid_retriever import HybridRetriever
from src.reranker import CrossEncoderReranker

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
    parser.add_argument("--depth", type=int, default=20,
                        help="candidate pool size before reranking")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rerank-text", choices=["full", "signpost"],
                        default="full",
                        help="full: name+signature+docstring+source; "
                             "signpost: name+signature+docstring only")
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
    print(f"rerank pool depth={args.depth}, keep top {args.k}, "
          f"rerank text={args.rerank_text}")

    hybrid = HybridRetriever(chunks, depth=args.depth)
    reranker = CrossEncoderReranker(text_mode=args.rerank_text)
    seeds = [json.loads(line) for line in
             open(Path(__file__).parent.parent / "eval" / "seed_questions.jsonl")]

    names = ["Embeddings", "Emb+Rerank", "Hybrid+Rerank"]
    totals = {name: [0, 0, 0.0] for name in names}
    for seed in seeds:
        emb_pool = hybrid.embeddings.search(seed["question"], k=args.depth)
        runs = {
            "Embeddings": emb_pool[:args.k],
            "Emb+Rerank": reranker.rerank(seed["question"], emb_pool, k=args.k),
            "Hybrid+Rerank": reranker.rerank(
                seed["question"],
                hybrid.search(seed["question"], k=args.depth),
                k=args.k,
            ),
        }
        for name, results in runs.items():
            rank, strict = score(results, seed)
            totals[name][0] += rank is not None
            totals[name][1] += strict
            totals[name][2] += 1.0 / rank if rank else 0.0

        wanted = {seed["expected_symbol"], *seed["acceptable_symbols"]}
        results = runs["Emb+Rerank"]
        rank, strict = score(results, seed)
        print(f"\n{seed['id']}: {seed['question']}")
        print(f"  expected: {seed['expected_symbol']}  "
              f"-> {'strict hit' if strict else 'strict MISS'}"
              f"{', lenient rank ' + str(rank) if rank else ', lenient MISS'}")
        for c, rerank_score in results:
            mark = "*" if c.qualified_name in wanted else " "
            print(f"  {mark} {rerank_score:.4f}  {c.qualified_name}  {c.citation}")

    print(f"\n{'Retriever':<15} {'Lenient R@' + str(args.k):<12} "
          f"{'Strict R@' + str(args.k):<12} MRR")
    for name in names:
        hits, strict_hits, rr_sum = totals[name]
        print(f"{name:<15} {hits}/{len(seeds)} = {hits / len(seeds):.2f}   "
              f"{strict_hits}/{len(seeds)} = {strict_hits / len(seeds):.2f}   "
              f"{rr_sum / len(seeds):.3f}")


if __name__ == "__main__":
    main()
