"""Tests for the LLM clients (mock + NIM with injected transport)."""
import io
import json
import unittest

from nim_agent.llm import CerebrasClient, MockLLMClient, NIMClient


class _FakeResp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self._payload).encode()


def _ok_urlopen(payload_text):
    def urlopen(req, timeout=None):
        return _FakeResp({"choices": [{"message": {"content": payload_text}}]})
    return urlopen


class TestMockClient(unittest.TestCase):
    def setUp(self):
        self.client = MockLLMClient()

    def test_plan_routes_arithmetic_to_calculator(self):
        out = json.loads(self.client.complete(
            "TASK: plan\nQuestion: What is 17 * 24 + 3?\nPassages:\n(none)\n"))
        self.assertEqual(out["tool"], "calculator")
        self.assertIn("17 * 24 + 3", out["args"]["expression"])

    def test_plan_routes_config_to_lookup(self):
        out = json.loads(self.client.complete(
            "TASK: plan\nQuestion: What is the default rollout percentage?\nPassages:\n(none)\n"))
        self.assertEqual(out["tool"], "lookup_config")

    def test_plan_returns_none_when_nothing_relevant(self):
        out = json.loads(self.client.complete(
            "TASK: plan\nQuestion: What is the capital of France?\nPassages:\n(none)\n"))
        self.assertIsNone(out["tool"])

    def test_synthesize_refuses_without_evidence(self):
        out = self.client.complete(
            "TASK: synthesize\nQuestion: What is the capital of France?\n"
            "Passages:\n(none)\nTool observations:\n(none)\n")
        self.assertIn("don't know", out.lower())

    def test_synthesize_returns_observations(self):
        out = self.client.complete(
            "TASK: synthesize\nQuestion: What is 2 + 2?\nPassages:\n(none)\n"
            "Tool observations:\ncalculator(2 + 2) = 4\n")
        self.assertIn("4", out)


class TestNIMClient(unittest.TestCase):
    def test_from_env_without_key_returns_none(self):
        self.assertIsNone(NIMClient.from_env(env={}))

    def test_from_env_with_key_uses_nim_defaults(self):
        client = NIMClient.from_env(env={"NVIDIA_API_KEY": "test-key"})
        self.assertIsNotNone(client)
        self.assertEqual(client.base_url, "https://integrate.api.nvidia.com/v1")
        self.assertEqual(client.model, "nvidia/nemotron-3.5-lightning-30b-a3b")

    def test_from_env_env_overrides_win(self):
        client = NIMClient.from_env(env={
            "NVIDIA_API_KEY": "k",
            "NIM_BASE_URL": "https://example.invalid/v1",
            "NIM_MODEL": "other/model",
        })
        self.assertEqual(client.base_url, "https://example.invalid/v1")
        self.assertEqual(client.model, "other/model")

    def test_requires_key(self):
        with self.assertRaises(ValueError):
            NIMClient(api_key="")

    def test_complete_posts_chat_completions_and_parses(self):
        seen = {}

        def urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["auth"] = req.headers.get("Authorization")
            body = json.loads(req.data.decode())
            seen["model"] = body["model"]
            return _FakeResp({"choices": [{"message": {"content": "hello"}}]})

        client = NIMClient("k", urlopen=urlopen)
        self.assertEqual(client.complete("hi"), "hello")
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        self.assertEqual(seen["auth"], "Bearer k")
        self.assertEqual(seen["model"], "nvidia/nemotron-3.5-lightning-30b-a3b")

    def test_complete_raises_on_http_error(self):
        def urlopen(req, timeout=None):
            return _FakeResp({}, status=401)

        client = NIMClient("k", urlopen=urlopen)
        with self.assertRaises(RuntimeError):
            client.complete("hi")


class TestCerebrasClient(unittest.TestCase):
    def test_from_env_without_key_returns_none(self):
        self.assertIsNone(CerebrasClient.from_env(env={}))

    def test_from_env_with_key_uses_cerebras_defaults(self):
        client = CerebrasClient.from_env(env={"CEREBRAS_API_KEY": "test-key"})
        self.assertIsNotNone(client)
        self.assertEqual(client.base_url, "https://api.cerebras.ai/v1")
        self.assertEqual(client.model, "gpt-oss-120b")

    def test_from_env_env_overrides_win(self):
        client = CerebrasClient.from_env(env={
            "CEREBRAS_API_KEY": "k",
            "CEREBRAS_BASE_URL": "https://example.invalid/v1",
            "CEREBRAS_MODEL": "qwen-3.8-27b",
        })
        self.assertEqual(client.base_url, "https://example.invalid/v1")
        self.assertEqual(client.model, "qwen-3.8-27b")

    def test_requires_key(self):
        with self.assertRaises(ValueError):
            CerebrasClient(api_key="")

    def test_complete_posts_chat_completions_and_parses(self):
        seen = {}

        def urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["auth"] = req.headers.get("Authorization")
            body = json.loads(req.data.decode())
            seen["model"] = body["model"]
            return _FakeResp({"choices": [{"message": {"content": "hello"}}]})

        client = CerebrasClient("k", urlopen=urlopen)
        self.assertEqual(client.complete("hi"), "hello")
        self.assertTrue(seen["url"].endswith("/chat/completions"))
        self.assertEqual(seen["auth"], "Bearer k")
        self.assertEqual(seen["model"], "gpt-oss-120b")


if __name__ == "__main__":
    unittest.main()
