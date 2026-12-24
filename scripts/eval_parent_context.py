#!/usr/bin/env python3
"""Parent-context embedding experiment.

Error analysis found 5 of 7 strict misses never enter the embedding
top-20 pool, and every miss is a fit method whose parent class chunk
matches the question better than the method itself. Hypothesis: embedding
each method with its parent class name/signature/docstring-head prepended
pulls those methods into the pool, raising strict Recall@5.

Four runs in one pass (20 questions, class chunks kept):
  Embeddings            -- baseline pool, top 5
  Emb+Rerank            -- current best, strict 0.65
  ParentEmb             -- parent-context embeddings, top 5
  ParentEmb+Rerank      -- parent-context pool + signpost rerank

Examples (from the sklearn-rag-starter folder, venv active):
    python scripts\\eval_parent_context.py scikit-learn --keep-classes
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


def score(results, seed):
    wanted = {seed["expected_symbol"], *seed["acceptable_symbols"]}
    rank = next((i + 1 for i, (c, _) in enumerate(results)
                 if c.qualified_name in wanted), None)
    strict = any(c.qualified_name == seed["expected_symbol"] for c, _ in results)
    return rank, strict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="path to the scikit-learn clone")
    parser.add_argument("--keep-classes", action="store_true")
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

    baseline = EmbeddingRetriever(chunks)
    parent = EmbeddingRetriever(chunks, parent_context=True)
    reranker = CrossEncoderReranker(text_mode="signpost")
    seeds = [json.loads(line) for line in
             open(Path(__file__).parent.parent / "eval" / "seed_questions.jsonl")]

    names = ["Embeddings", "Emb+Rerank", "ParentEmb", "ParentEmb+Rerank"]
    totals = {name: [0, 0, 0.0] for name in names}
    for seed in seeds:
        base_pool = baseline.search(seed["question"], k=args.depth)
        parent_pool = parent.search(seed["question"], k=args.depth)
        runs = {
            "Embeddings": base_pool[:args.k],
            "Emb+Rerank": reranker.rerank(seed["question"], base_pool, k=args.k),
            "ParentEmb": parent_pool[:args.k],
            "ParentEmb+Rerank": reranker.rerank(
                seed["question"], parent_pool, k=args.k),
        }
        for name, results in runs.items():
            rank, strict = score(results, seed)
            totals[name][0] += rank is not None
            totals[name][1] += strict
            totals[name][2] += 1.0 / rank if rank else 0.0
        print(f"{seed['id']}: expected {seed['expected_symbol']}  "
              + "  ".join(
                  f"{name}={'hit' if score(runs[name], seed)[1] else 'miss'}"
                  for name in names))

    print(f"\n{'Retriever':<17} {'Lenient R@' + str(args.k):<12} "
          f"{'Strict R@' + str(args.k):<12} MRR")
    for name in names:
        hits, strict_hits, rr_sum = totals[name]
        print(f"{name:<17} {hits}/{len(seeds)} = {hits / len(seeds):.2f}   "
              f"{strict_hits}/{len(seeds)} = {strict_hits / len(seeds):.2f}   "
              f"{rr_sum / len(seeds):.3f}")


if __name__ == "__main__":
    main()
