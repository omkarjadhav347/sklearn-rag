#!/usr/bin/env python3
"""Inheritance-aliases experiment.

Base-class methods (BaseForest.fit, BaseSGD.fit, BaseSearchCV.fit) miss
questions naming their public subclasses because the subclass name never
appears in the method chunk. Hypothesis: prepending subclass aliases
("Also answers questions about: RandomForestClassifier.fit, ...") to the
embedding text pulls them into the candidate pool; adding the same
aliases to the rerank signpost may also stop the cross-encoder demoting
them.

Four runs in one pass (20 questions, class chunks kept):
  Emb+Rerank          -- current best, strict 0.65
  AliasEmb            -- alias embeddings, top 5
  AliasEmb+Rerank     -- alias pool, plain signpost rerank
  AliasEmb+AliasRerank-- alias pool, alias signpost rerank

Examples (from the sklearn-rag-starter folder, venv active):
    python scripts\\eval_aliases.py scikit-learn --keep-classes
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.embedding_retriever import EmbeddingRetriever
from src.inheritance import build_alias_map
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
    parser.add_argument("--questions", default="seed_questions.jsonl",
                        help="eval file in eval/ (e.g. questions_expanded.jsonl)")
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
    alias_map = build_alias_map(chunks)
    print(f"{len(chunks)} chunks indexed, {len(alias_map)} methods with "
          f"inheritance aliases, pool depth={args.depth}")

    baseline = EmbeddingRetriever(chunks)
    aliased = EmbeddingRetriever(chunks, inheritance_aliases=True)
    reranker = CrossEncoderReranker(text_mode="signpost")
    alias_reranker = CrossEncoderReranker(text_mode="signpost",
                                          alias_map=alias_map)
    seeds = [json.loads(line) for line in
             open(Path(__file__).parent.parent / "eval" / args.questions)]

    names = ["Emb+Rerank", "AliasEmb", "AliasEmb+Rerank",
             "AliasEmb+AliasRerank"]
    totals = {name: [0, 0, 0.0] for name in names}
    for seed in seeds:
        base_pool = baseline.search(seed["question"], k=args.depth)
        alias_pool = aliased.search(seed["question"], k=args.depth)
        runs = {
            "Emb+Rerank": reranker.rerank(seed["question"], base_pool, k=args.k),
            "AliasEmb": alias_pool[:args.k],
            "AliasEmb+Rerank": reranker.rerank(
                seed["question"], alias_pool, k=args.k),
            "AliasEmb+AliasRerank": alias_reranker.rerank(
                seed["question"], alias_pool, k=args.k),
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

    print(f"\n{'Retriever':<22} {'Lenient R@' + str(args.k):<12} "
          f"{'Strict R@' + str(args.k):<12} MRR")
    for name in names:
        hits, strict_hits, rr_sum = totals[name]
        print(f"{name:<22} {hits}/{len(seeds)} = {hits / len(seeds):.2f}   "
              f"{strict_hits}/{len(seeds)} = {strict_hits / len(seeds):.2f}   "
              f"{rr_sum / len(seeds):.3f}")


if __name__ == "__main__":
    main()
