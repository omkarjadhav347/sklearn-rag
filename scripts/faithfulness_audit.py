#!/usr/bin/env python3
"""Faithfulness audit over the saved generation answers (no API calls).

Reads eval/generation_answers.jsonl (written by eval_generation.py),
pairs every claim sentence with its citation(s), flags uncited claims
and claims whose named identifiers never appear in the cited lines,
and writes eval/faithfulness_review.md: a checklist for the human
supported / unsupported verdict on each claim.

Usage (Command Prompt, venv active, from the sklearn-rag-starter folder):
    python scripts\\faithfulness_audit.py scikit-learn
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.faithfulness import audit_record, summarise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="path to the scikit-learn clone")
    parser.add_argument("--answers", default=None,
                        help="answers jsonl (default eval/generation_answers.jsonl)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    answers_path = Path(args.answers) if args.answers else \
        root / "eval" / "generation_answers.jsonl"
    records = [json.loads(line) for line in
               answers_path.read_text(encoding="utf-8").splitlines() if line]
    audits = [audit_record(r, Path(args.repo)) for r in records]
    summary = summarise(audits)

    lines = ["# Faithfulness review", "",
             "Tick each claim: does the cited code actually support it?",
             "Flags are tripwires, not verdicts — read flagged claims first.", ""]
    for audit in audits:
        if audit["refused"]:
            continue
        lines += [f"## {audit['id']} — {audit['question']}", ""]
        for claim in audit["claims"]:
            mark = f"  ⚠ {claim['flag']}" if claim["flag"] else ""
            lines.append(f"- [ ] supported  {claim['claim']}{mark}")
        lines.append("")
    out = root / "eval" / "faithfulness_review.md"
    out.write_text("\n".join(lines), encoding="utf-8")

    print(f"Faithfulness audit over {summary['answered']} answered questions:")
    print(f"  claims: {summary['claims']}  "
          f"(cited {summary['cited_claims']}, "
          f"uncited {summary['uncited_claims']})")
    if summary["checkable_claims"]:
        print(f"  identifier support: {summary['identifier_supported']}/"
              f"{summary['checkable_claims']} cited claims name an "
              f"identifier that appears in their cited lines")
    print(f"  flagged for first read: {len(summary['flagged'])}")
    for claim in summary["flagged"][:10]:
        print(f"    ⚠ {claim['flag']}: {claim['claim'][:110]}")
    print(f"  review sheet saved to {out}")


if __name__ == "__main__":
    main()
