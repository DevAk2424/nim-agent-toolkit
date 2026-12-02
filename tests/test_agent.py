"""Tests for the agent loop in mock mode (offline, deterministic)."""
import unittest
from pathlib import Path

from nim_agent.agent import Agent
from nim_agent.llm import MockLLMClient

DOCS = Path(__file__).resolve().parent.parent / "docs"


class TestAgentMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = Agent(DOCS, llm=MockLLMClient(), mode="mock")

    def test_grounded_answer_cites_nim_doc(self):
        ans = self.agent.ask("What is the NIM endpoint URL?")
        self.assertIn("integrate.api.nvidia.com", ans.text)
        self.assertIn("nim.md", ans.citations)
        self.assertEqual(ans.source, "mock")

    def test_model_answer(self):
        ans = self.agent.ask("Which model does the NIM preset use?")
        self.assertIn("nvidia/nemotron-3.5-lightning-30b-a3b", ans.text)

    def test_calculator_tool_used(self):
        ans = self.agent.ask("What is 17 * 24 + 3?")
        self.assertIn("411", ans.text)
        tools = [c["tool"] for c in ans.tool_calls]
        self.assertIn("calculator", tools)

    def test_config_lookup_used(self):
        ans = self.agent.ask("What is the default rollout percentage?")
        self.assertIn("50%", ans.text)
        tools = [c["tool"] for c in ans.tool_calls]
        self.assertIn("lookup_config", tools)

    def test_refuses_unknown_question(self):
        ans = self.agent.ask("What is the capital of France?")
        self.assertIn("don't know", ans.text.lower())
        self.assertEqual(ans.citations, [])

    def test_empty_question_refuses(self):
        ans = self.agent.ask("   ")
        self.assertIn("don't know", ans.text.lower())

    def test_latency_recorded(self):
        ans = self.agent.ask("What is 2 + 2?")
        self.assertGreaterEqual(ans.latency_ms, 0)
        self.assertLess(ans.latency_ms, 5000)

    def test_from_env_without_key_is_mock(self):
        from unittest import mock
        with mock.patch.dict("os.environ", {}, clear=True):
            a = Agent.from_env(DOCS)
        self.assertEqual(a.mode, "mock")


if __name__ == "__main__":
    unittest.main()
