"""Method-boost post-rerank adjustment.

Strict misses were mostly `fit` methods losing to their own class
chunk. A bonus for method chunks whose class (or alias class) is named
in the question, plus a small penalty for bare class chunks, lifted
strict Recall@5 0.72 -> 0.76 on the 50-question benchmark with lenient
Recall@5 unchanged at 1.00 (sweep in scripts/eval_method_boost.py;
bonus 1.5 / penalty 0.5 chosen as the smallest values reaching 0.76).
"""

import re

BONUS = 1.5
PENALTY = 0.5


def apply_method_boost(question, ranked, alias_map,
                       bonus=BONUS, penalty=PENALTY):
    """ranked: list[(chunk, score)] -> re-sorted list[(chunk, score)]."""
    scored = []
    for chunk, score in ranked:
        s = score
        if "." in chunk.qualified_name:
            class_name = chunk.qualified_name.split(".")[0]
            aliases = alias_map.get(chunk.qualified_name, [])
            names = [class_name] + [a.split(".")[0] for a in aliases]
            if any(re.search(rf"\b{re.escape(n)}\b", question)
                   for n in names):
                s += bonus
        else:
            s -= penalty
        scored.append((chunk, s))
    scored.sort(key=lambda x: -x[1])
    return scored
