#!/usr/bin/env python3
"""Generation evaluation: all 20 questions through the full RAG pipeline.

For each eval question: retrieve (alias embeddings -> top-20 pool ->
alias signpost rerank -> top 5), generate a cited answer with Gemini,
then score:
  - answered vs honest refusal ("The retrieved code does not answer this")
  - citation validity: fraction of citations pointing inside retrieved
    chunks (hallucinated citations are the failure to watch)
  - expected symbol mentioned in the answer (rough correctness proxy)

Answers are saved to eval/generation_answers.jsonl for manual review —
automatic scores cannot judge whether a claim is actually supported by
its citation; that faithfulness check is the next step.

Uses 20 Gemini free-tier requests. Set the key first (Command Prompt):
    set GEMINI_API_KEY=your-key-here
    python scripts\\eval_generation.py scikit-learn
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_tree
from src.embedding_retriever import EmbeddingRetriever
from src.generator import generate_answer, validate_citations
from src.inheritance import build_alias_map
from src.reranker import CrossEncoderReranker

EVAL_MODULES = ["ensemble", "linear_model", "preprocessing", "model_selection"]
REFUSAL = "does not answer this"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="path to the scikit-learn clone")
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--questions", default="seed_questions.jsonl",
                        help="eval file in eval/ (e.g. questions_expanded.jsonl)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=2.0,
                        help="seconds between API calls (free-tier limits)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only run the first N questions")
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
    seeds = [json.loads(line) for line in
             open(Path(__file__).parent.parent / "eval" / args.questions)]
    if args.limit:
        seeds = seeds[:args.limit]

    records = []
    for seed in seeds:
        pool = embeddings.search(seed["question"], k=args.depth)
        top = reranker.rerank(seed["question"], pool, k=args.k)
        top_chunks = [c for c, _ in top]
        answer = generate_answer(seed["question"], top_chunks)
        check = validate_citations(answer, top_chunks)
        refused = REFUSAL in answer
        mentioned = seed["expected_symbol"] in answer or any(
            s in answer for s in seed["acceptable_symbols"])
        record = {
            "id": seed["id"],
            "question": seed["question"],
            "expected_symbol": seed["expected_symbol"],
            "retrieved": [c.qualified_name for c in top_chunks],
            "answer": answer,
            "refused": refused,
            "expected_mentioned": mentioned,
            "citations": check["cited"],
            "valid_citations": len(check["valid"]),
            "hallucinated_citations": check["hallucinated"],
        }
        records.append(record)
        print(f"{seed['id']}: {'REFUSED' if refused else 'answered'}  "
              f"citations {len(check['valid'])}/{len(check['cited'])} valid  "
              f"expected {'mentioned' if mentioned else 'NOT mentioned'}")
        time.sleep(args.sleep)

    out = Path(__file__).parent.parent / "eval" / "generation_answers.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")

    answered = sum(1 for r in records if not r["refused"])
    total_cited = sum(len(r["citations"]) for r in records)
    total_valid = sum(r["valid_citations"] for r in records)
    mentioned = sum(1 for r in records if r["expected_mentioned"])
    print(f"\nGeneration eval over {len(records)} questions:")
    print(f"  answered: {answered}/{len(records)} "
          f"(refused {len(records) - answered})")
    print(f"  citation validity: {total_valid}/{total_cited} "
          f"= {total_valid / total_cited:.2f}" if total_cited else
          "  citation validity: no citations produced")
    print(f"  expected symbol mentioned: {mentioned}/{len(records)}")
    print(f"  answers saved to {out}")


if __name__ == "__main__":
    main()
