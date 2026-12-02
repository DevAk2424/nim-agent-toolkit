"""Tests for the eval harness: all cases must pass in mock mode."""
import unittest
from pathlib import Path

from evals.run_evals import load_cases, run_evals
from nim_agent.agent import Agent
from nim_agent.llm import MockLLMClient

ROOT = Path(__file__).resolve().parent.parent


class TestEvals(unittest.TestCase):
    def test_all_cases_pass_in_mock_mode(self):
        agent = Agent(ROOT / "docs", llm=MockLLMClient(), mode="mock")
        summary = run_evals(agent, load_cases())
        failures = [r for r in summary["results"] if not r["passed"]]
        self.assertEqual(summary["passed"], summary["total"],
                         msg=f"failing cases: {failures}")
        self.assertEqual(summary["total"], 8)

    def test_eval_latency_is_fast_in_mock_mode(self):
        agent = Agent(ROOT / "docs", llm=MockLLMClient(), mode="mock")
        summary = run_evals(agent, load_cases())
        # Mock mode is local and deterministic: p50 should be well under 1s.
        self.assertLess(summary["latency_ms_p50"], 1000)


if __name__ == "__main__":
    unittest.main()
