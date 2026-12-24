"""Smoke tests for the inheritance alias map."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_source
from src.inheritance import build_alias_map

SOURCE = '''
class BaseForest:
    def fit(self, X, y):
        pass

class RandomForestClassifier(BaseForest):
    pass

class ExtraTreesClassifier(BaseForest):
    def fit(self, X, y):
        pass
'''


def test_aliases_include_non_overriding_subclasses():
    chunks = chunk_source(SOURCE, path="sklearn/ensemble/_forest.py")
    alias_map = build_alias_map(chunks)
    aliases = alias_map[("sklearn/ensemble/_forest.py", "BaseForest.fit")]
    assert aliases == ["RandomForestClassifier.fit"]
