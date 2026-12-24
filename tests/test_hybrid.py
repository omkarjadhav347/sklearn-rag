import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunker import chunk_source
from src.hybrid_retriever import rrf_fuse

SAMPLE = '''
class BaseForest:
    def fit(self, X, y):
        return self

class RandomForestClassifier(BaseForest):
    def predict(self, X):
        return [0] * len(X)
'''


class TestRrfFuse(unittest.TestCase):
    def setUp(self):
        chunks = chunk_source(SAMPLE, path="sklearn/ensemble/_forest.py")
        self.by_name = {c.qualified_name: c for c in chunks}

    def test_chunk_both_retrievers_like_wins(self):
        fit = self.by_name["BaseForest.fit"]
        predict = self.by_name["RandomForestClassifier.predict"]
        tfidf = [(predict, 0.9), (fit, 0.8)]
        embeddings = [(fit, 0.7), (predict, 0.1)]
        # Equal weights + mirrored ranks tie; give embeddings more weight
        # and the chunk it ranks first must win.
        fused = rrf_fuse([tfidf, embeddings], weights=[1.0, 2.0], k=2)
        self.assertEqual(fused[0][0].qualified_name, "BaseForest.fit")

    def test_scores_are_ignored_only_ranks_count(self):
        fit = self.by_name["BaseForest.fit"]
        predict = self.by_name["RandomForestClassifier.predict"]
        fused = rrf_fuse(
            [[(fit, 100.0)], [(predict, 0.001)]],
            weights=[1.0, 1.0], k=2,
        )
        self.assertAlmostEqual(fused[0][1], fused[1][1])


if __name__ == "__main__":
    unittest.main()
