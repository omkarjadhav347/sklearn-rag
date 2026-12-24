import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_source

SAMPLE = '''
class BaseForest:
    """Base class for forests."""

    def fit(self, X, y):
        """Fit the forest."""
        return self


class RandomForestClassifier(BaseForest):
    def predict(self, X):
        return [0] * len(X)


def helper(x):
    return x + 1
'''


class TestChunker(unittest.TestCase):
    def setUp(self):
        self.chunks = chunk_source(SAMPLE, path="sklearn/ensemble/_forest.py")
        self.by_name = {c.qualified_name: c for c in self.chunks}

    def test_finds_classes_methods_and_functions(self):
        self.assertEqual(
            set(self.by_name),
            {"BaseForest", "BaseForest.fit", "RandomForestClassifier",
             "RandomForestClassifier.predict", "helper"},
        )

    def test_kinds_and_metadata(self):
        fit = self.by_name["BaseForest.fit"]
        self.assertEqual(fit.kind, "method")
        self.assertEqual(fit.docstring, "Fit the forest.")
        self.assertIn("def fit(self, X, y)", fit.signature)
        self.assertTrue(fit.citation.startswith("sklearn/ensemble/_forest.py:"))
        self.assertLess(fit.start_line, fit.end_line)

    def test_class_signature_shows_parent(self):
        self.assertEqual(
            self.by_name["RandomForestClassifier"].signature,
            "class RandomForestClassifier(BaseForest)",
        )


if __name__ == "__main__":
    unittest.main()
