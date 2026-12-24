"""Inheritance alias map for method chunks.

Error analysis (22 Dec 2026): base-class methods such as BaseForest.fit,
BaseSGD.fit and BaseSearchCV.fit never enter the embedding pool for
questions naming their public subclasses (RandomForestClassifier,
SGDClassifier, GridSearchCV), because the method chunk's text does not
contain the subclass name at all.

This module builds, from the chunked corpus itself, a map from each
method chunk to the subclass-qualified names it also answers for:
BaseForest.fit -> [RandomForestClassifier.fit, ExtraTreesClassifier.fit,
...]. A subclass that overrides the method is excluded — its own chunk
is the right answer then. Base classes are resolved by simple name,
preferring a class in the same file, then a globally unique name;
ambiguous or external bases (BaseEstimator, ABC, ...) are skipped.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque

from src.chunker import Chunk

_BASES_RE = re.compile(r"^class \w+\((.*)\)$")


def _base_names(signature: str) -> list[str]:
    match = _BASES_RE.match(signature)
    if not match:
        return []
    names = []
    for part in match.group(1).split(","):
        part = part.strip()
        if part:
            names.append(part.rsplit(".", 1)[-1])
    return names


def build_alias_map(chunks: list[Chunk]) -> dict[tuple[str, str], list[str]]:
    """Map (path, qualified method name) -> subclass alias names."""
    classes = [c for c in chunks if c.kind == "class"]
    by_simple_name: dict[str, list[Chunk]] = defaultdict(list)
    for c in classes:
        by_simple_name[c.qualified_name.rsplit(".", 1)[-1]].append(c)

    # Resolve each class's bases to class chunks in the corpus.
    # children[base qualified name] = [subclass chunks]
    children: dict[str, list[Chunk]] = defaultdict(list)
    for c in classes:
        for base in _base_names(c.signature):
            candidates = by_simple_name.get(base, [])
            same_file = [x for x in candidates if x.path == c.path]
            resolved = None
            if len(same_file) == 1:
                resolved = same_file[0]
            elif len(candidates) == 1:
                resolved = candidates[0]
            if resolved is not None and resolved is not c:
                children[resolved.qualified_name].append(c)

    # Methods each class defines itself (to exclude overrides).
    own_methods: dict[str, set[str]] = defaultdict(set)
    for c in chunks:
        if c.kind == "method" and "." in c.qualified_name:
            parent, method = c.qualified_name.rsplit(".", 1)
            own_methods[parent].add(method)

    def descendants(class_name: str) -> list[Chunk]:
        seen, out, queue = set(), [], deque(children.get(class_name, []))
        while queue:
            node = queue.popleft()
            if node.qualified_name in seen:
                continue
            seen.add(node.qualified_name)
            out.append(node)
            queue.extend(children.get(node.qualified_name, []))
        return out

    alias_map: dict[tuple[str, str], list[str]] = {}
    for c in chunks:
        if c.kind != "method" or "." not in c.qualified_name:
            continue
        parent, method = c.qualified_name.rsplit(".", 1)
        aliases = [
            f"{sub.qualified_name}.{method}"
            for sub in descendants(parent)
            if method not in own_methods.get(sub.qualified_name, set())
        ]
        if aliases:
            alias_map[(c.path, c.qualified_name)] = sorted(aliases)
    return alias_map


def alias_header(aliases: list[str], cap: int = 12) -> str:
    shown = aliases[:cap]
    return "Also answers questions about: " + ", ".join(shown)
