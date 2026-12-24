#!/usr/bin/env python3
"""Inspect chunks for a Python file or directory.

Examples:
    python scripts/print_chunks.py /path/to/scikit-learn/sklearn/ensemble/_forest.py --limit 20
    python scripts/print_chunks.py /path/to/scikit-learn/sklearn/ensemble --summary
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_file, chunk_tree


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="Python file or directory to chunk")
    parser.add_argument("--limit", type=int, default=20, help="chunks to print")
    parser.add_argument("--summary", action="store_true", help="counts only")
    parser.add_argument("--full", action="store_true", help="print full source per chunk")
    args = parser.parse_args()

    target = Path(args.target)
    chunks = chunk_tree(target) if target.is_dir() else chunk_file(target)

    print(f"{len(chunks)} chunks from {target}")
    print("by kind:", dict(Counter(c.kind for c in chunks)))
    print("with docstrings:", sum(1 for c in chunks if c.docstring), "/", len(chunks))
    if args.summary:
        return

    for chunk in chunks[: args.limit]:
        print(f"\n--- {chunk.qualified_name} ({chunk.kind}) {chunk.citation}")
        print(chunk.signature)
        if chunk.docstring:
            print("doc:", chunk.docstring.splitlines()[0][:120])
        if args.full:
            print(chunk.source)


if __name__ == "__main__":
    main()
