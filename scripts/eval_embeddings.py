#!/usr/bin/env python3
"""Embedding retrieval evaluation on the seed questions.

Same protocol as scripts/eval_baseline.py (TF-IDF), so numbers are directly
comparable. First run downloads the embedding model (~130MB) and embeds all
chunks; later runs reuse index/embeddings.npz.

Setup (inside the activated venv):
    pip install fastembed numpy

Examples (from the sklearn-rag-starter folder):
    python scripts/eval_embeddings.py scikit-learn --keep-classes
    python scripts/eval_embeddings.py scikit-learn
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.embedding_retriever import DEFAULT_MODEL, EmbeddingRetriever

EVAL_MODULES = ["ensemble", "linear_model", "preprocessing", "model_selection"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="path to the scikit-learn clone")
    parser.add_argument("--keep-classes", action="store_true")
    parser.add_argument("--class-signpost", action="store_true",
                        help="embed class chunks as signature+docstring only")
    parser.add_argument("--no-docstrings", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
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
          f"({'with' if args.keep_classes else 'without'} class chunks, "
          f"{'code only' if args.no_docstrings else 'code+docstring'})")
    print(f"model: {args.model}")

    retriever = EmbeddingRetriever(
        chunks, model_name=args.model,
        include_docstring=not args.no_docstrings,
        class_signpost=args.class_signpost,
    )
    seeds = [json.loads(line) for line in
             open(Path(__file__).parent.parent / "eval" / "seed_questions.jsonl")]

    hits = 0
    strict_hits = 0
    reciprocal_ranks = []
    for seed in seeds:
        wanted = {seed["expected_symbol"], *seed["acceptable_symbols"]}
        results = retriever.search(seed["question"], k=args.k)
        rank = next((i + 1 for i, (c, _) in enumerate(results)
                     if c.qualified_name in wanted), None)
        hits += rank is not None
        strict_hits += any(c.qualified_name == seed['expected_symbol'] for c, _ in results)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        print(f"\n{seed['id']}: {seed['question']}")
        print(f"  expected: {seed['expected_symbol']}  "
              f"-> {'hit at rank ' + str(rank) if rank else 'MISS'}")
        for c, score in results:
            mark = "*" if c.qualified_name in wanted else " "
            print(f"  {mark} {score:.3f}  {c.qualified_name}  {c.citation}")

    print(f"\nRecall@{args.k} (lenient, expected-or-acceptable): {hits}/{len(seeds)} = {hits / len(seeds):.2f}")
    print(f"Recall@{args.k} (strict, expected only): {strict_hits}/{len(seeds)} = {strict_hits / len(seeds):.2f}")
    print(f"MRR: {sum(reciprocal_ranks) / len(reciprocal_ranks):.3f}")


if __name__ == "__main__":
    main()
