#!/usr/bin/env python3
"""Interactive demo: ask the scikit-learn codebase questions, get cited answers.

Loads the best pipeline once (alias-aware embeddings -> top-20 pool ->
alias-aware signpost rerank -> top 5 -> Gemini cited answer), then loops
so you can ask many questions without re-indexing.

Setup (once per Command Prompt window, from sklearn-rag-starter):
    set GEMINI_API_KEY=your-key-here
(Never screenshot or share that line.)

Run:
    python scripts\\demo.py scikit-learn
    python scripts\\demo.py scikit-learn --retrieval-only   (no API key needed)

Type a question and press Enter. Type quit to exit.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.embedding_retriever import EmbeddingRetriever
from src.generator import generate_answer, validate_citations
from src.inheritance import build_alias_map
from src.method_boost import apply_method_boost
from src.reranker import CrossEncoderReranker

EVAL_MODULES = ["ensemble", "linear_model", "preprocessing", "model_selection"]
EXAMPLES = [
    "Where is RandomForestClassifier's fitting implemented?",
    "How does train_test_split shuffle the data?",
    "Where is GridSearchCV's fit loop implemented?",
    "How does StandardScaler compute mean and variance?",
]


def load_pipeline(repo: Path):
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
    return embeddings, reranker, alias_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="path to the scikit-learn clone")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="show retrieved chunks only, no API call")
    args = parser.parse_args()

    embeddings, reranker, alias_map = load_pipeline(Path(args.repo))
    print("\nsklearn-rag demo — ask about the scikit-learn codebase.")
    print("Examples:")
    for ex in EXAMPLES:
        print(f"  - {ex}")
    print("Type quit to exit.\n")

    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            break
        pool = embeddings.search(question, k=20)
        top = apply_method_boost(question, reranker.rerank(question, pool, k=20), alias_map)[:5]
        top_chunks = [c for c, _ in top]
        print("\nRetrieved chunks:")
        for i, (c, score) in enumerate(top, start=1):
            print(f" {i}. {score:.4f}  {c.qualified_name}  [{c.citation}]")
        if args.retrieval_only:
            print()
            continue
        try:
            answer = generate_answer(question, top_chunks)
        except Exception as exc:  # keep the demo alive on API hiccups
            print(f"\nGeneration failed: {exc}\n")
            continue
        print("\nAnswer:\n")
        print(answer)
        check = validate_citations(answer, top_chunks)
        print(f"\nCitation check: valid {len(check['valid'])}/"
              f"{len(check['cited'])}")
        if check["hallucinated"]:
            print(f"  WARNING hallucinated citations: {check['hallucinated']}")
        print()


if __name__ == "__main__":
    main()
