"""Tests for the TF-IDF retriever."""
import unittest
from pathlib import Path

from nim_agent.retriever import Retriever

DOCS = Path(__file__).resolve().parent.parent / "docs"


class TestRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Retriever(DOCS)

    def test_nim_endpoint_query_finds_nim_doc(self):
        hits = self.r.search("What is the NIM endpoint URL?", k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].doc_id, "nim.md")
        self.assertIn("integrate.api.nvidia.com", hits[0].text)

    def test_model_query_finds_model_name(self):
        hits = self.r.search("Which model does the NIM preset use?", k=3)
        self.assertTrue(hits)
        self.assertIn("nemotron-3.5-lightning-30b-a3b", " ".join(h.text for h in hits))

    def test_unrelated_query_returns_nothing(self):
        hits = self.r.search("What is the capital of France?", k=3)
        self.assertEqual(hits, [])

    def test_empty_query_returns_nothing(self):
        self.assertEqual(self.r.search("", k=3), [])

    def test_scores_are_positive_and_ranked(self):
        hits = self.r.search("feature flag rollout latency", k=3)
        self.assertTrue(hits)
        scores = [h.score for h in hits]
        self.assertTrue(all(s > 0 for s in scores))
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_k_limits_results(self):
        hits = self.r.search("the", k=1)
        self.assertLessEqual(len(hits), 1)


if __name__ == "__main__":
    unittest.main()
