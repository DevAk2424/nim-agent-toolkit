"""Tests for the three tools."""
import unittest
from pathlib import Path

from nim_agent.retriever import Retriever
from nim_agent.tools import CONFIG, calculator, lookup_config, search_docs

DOCS = Path(__file__).resolve().parent.parent / "docs"


class TestCalculator(unittest.TestCase):
    def test_basic_arithmetic(self):
        self.assertEqual(calculator("17 * 24 + 3"), "411")
        self.assertEqual(calculator("2 + 3 * 4"), "14")
        self.assertEqual(calculator("(10 - 4) / 3"), "2")
        self.assertEqual(calculator("2 ** 10"), "1024")

    def test_division_result(self):
        self.assertEqual(calculator("7 / 2"), "3.5")

    def test_rejects_code(self):
        for bad in ("__import__('os')", "open('/etc/passwd')", "1 + x", ""):
            with self.assertRaises(ValueError, msg=bad):
                calculator(bad)


class TestLookupConfig(unittest.TestCase):
    def test_known_keys(self):
        self.assertEqual(lookup_config("default_rollout_percentage"), "50%")
        self.assertEqual(lookup_config("default rollout"), "50%")
        self.assertEqual(lookup_config("default_nim_model"), "nvidia/nemotron-3.5-lightning-30b-a3b")

    def test_unknown_key_raises(self):
        with self.assertRaises(KeyError):
            lookup_config("database_password")

    def test_config_values_match_docs(self):
        # The store must agree with docs/config.md (the grounded source).
        doc = (DOCS / "config.md").read_text()
        for key, value in CONFIG.items():
            self.assertIn(value, doc, f"{key}={value} missing from docs/config.md")


class TestSearchDocs(unittest.TestCase):
    def test_returns_passages(self):
        r = Retriever(DOCS)
        hits = search_docs("SSE fan-out subscribers", r, k=2)
        self.assertTrue(hits)
        self.assertIn("50 subscribers", " ".join(h.text for h in hits))


if __name__ == "__main__":
    unittest.main()
