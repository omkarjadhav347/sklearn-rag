#!/usr/bin/env python3
"""Ask the scikit-learn codebase a question; get a cited answer.

End-to-end best pipeline from Week 1: alias-aware embeddings -> top-20
pool -> alias-aware signpost rerank -> top 5 chunks -> Gemini answer with
[path:start-end] citations, validated against the retrieved chunks.

Setup (once): get a free key at https://aistudio.google.com/apikey, then
in PowerShell, from the sklearn-rag-starter folder:
    $env:GEMINI_API_KEY = "your-key-here"

Examples:
    python scripts\\ask.py scikit-learn "Where is SGDClassifier's fitting loop implemented?"
    python scripts\\ask.py scikit-learn "How does Ridge handle alpha?" --dry-run
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.embedding_retriever import EmbeddingRetriever
from src.generator import build_prompt, generate_answer, validate_citations
from src.inheritance import build_alias_map
from src.method_boost import apply_method_boost
from src.reranker import CrossEncoderReranker

EVAL_MODULES = ["ensemble", "linear_model", "preprocessing", "model_selection"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="path to the scikit-learn clone")
    parser.add_argument("question")
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true",
                        help="print retrieved chunks and prompt, no API call")
    args = parser.parse_args()

    repo = Path(args.repo)
    chunks = []
    for module in EVAL_MODULES:
        module_chunks = chunk_tree(repo / "sklearn" / module)
        for c in module_chunks:
            c.path = f"sklearn/{module}/{c.path}"
        chunks.extend(module_chunks)
    print(f"{len(chunks)} chunks indexed")

    alias_map = build_alias_map(chunks)
    embeddings = EmbeddingRetriever(chunks, inheritance_aliases=True)
    reranker = CrossEncoderReranker(text_mode="signpost", alias_map=alias_map)
    pool = embeddings.search(args.question, k=args.depth)
    top = apply_method_boost(args.question, reranker.rerank(args.question, pool, k=20), alias_map)[:args.k]
    top_chunks = [c for c, _ in top]

    print("\nRetrieved chunks:")
    for i, (c, score) in enumerate(top, start=1):
        print(f" {i}. {score:.4f}  {c.qualified_name}  [{c.citation}]")

    if args.dry_run:
        print("\n--- Prompt that would be sent ---\n")
        print(build_prompt(args.question, top_chunks)[:4000])
        print("\n(dry run: no API call made)")
        return

    answer = generate_answer(args.question, top_chunks)
    print("\nAnswer:\n")
    print(answer)
    check = validate_citations(answer, top_chunks)
    print("\nCitation check:")
    print(f"  cited: {check['cited']}")
    print(f"  valid: {len(check['valid'])}/{len(check['cited'])}")
    if check["hallucinated"]:
        print(f"  WARNING hallucinated citations: {check['hallucinated']}")
    if not check["cited"]:
        print("  WARNING: answer contains no citations")


if __name__ == "__main__":
    main()
