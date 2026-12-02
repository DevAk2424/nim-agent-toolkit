"""Tests for the provider-agnostic LLM layer.

No network: every live client is driven with an injected urlopen that
captures the request and returns a canned payload. These tests prove
each provider builds the right request (URL, headers, model, body)
and parses its own response format — not that the real endpoints
answer (that needs a key, and is untested here).
"""
import io
import json
import unittest

from nim_agent.cli import main as cli_main
from nim_agent.llm import (
    ANTHROPIC_DEFAULT_MODEL,
    LLAMA_DEFAULT_MODEL,
    NIM_DEFAULT_MODEL,
    OPENAI_DEFAULT_MODEL,
    ClaudeClient,
    MetaClient,
    NIMClient,
    OpenAIClient,
    make_client,
)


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


class _Capturing:
    """urlopen stand-in that records the request and returns a payload."""

    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        return _FakeResp(self.payload)


def _oa_payload(text):
    return {"choices": [{"message": {"content": text}}]}


def _claude_payload(text):
    return {"content": [{"type": "text", "text": text}]}


class TestFactory(unittest.TestCase):
    def test_default_is_nim(self):
        client = make_client(env={"NVIDIA_API_KEY": "k"})
        self.assertIsInstance(client, NIMClient)
        self.assertEqual(client.provider, "nim")
        self.assertEqual(client.model, NIM_DEFAULT_MODEL)

    def test_llm_provider_env_selects_openai(self):
        client = make_client(env={"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "k"})
        self.assertIsInstance(client, OpenAIClient)
        self.assertEqual(client.model, OPENAI_DEFAULT_MODEL)

    def test_aliases_claude_and_llama(self):
        claude = make_client("claude", env={"ANTHROPIC_API_KEY": "k"})
        self.assertIsInstance(claude, ClaudeClient)
        meta = make_client("llama", env={"NVIDIA_API_KEY": "k"})
        self.assertIsInstance(meta, MetaClient)
        self.assertEqual(meta.model, LLAMA_DEFAULT_MODEL)

    def test_unknown_provider_raises(self):
        with self.assertRaises(ValueError):
            make_client("gemini", env={})

    def test_missing_key_returns_none(self):
        self.assertIsNone(make_client("openai", env={}))
        self.assertIsNone(make_client("anthropic", env={}))
        self.assertIsNone(make_client(env={}))

    def test_model_override(self):
        client = make_client("openai", env={"OPENAI_API_KEY": "k"},
                             model="gpt-4o")
        self.assertEqual(client.model, "gpt-4o")


class TestOpenAICompatibleProviders(unittest.TestCase):
    def test_nim_posts_chat_completions_with_bearer(self):
        cap = _Capturing(_oa_payload("hi"))
        c = NIMClient("k", urlopen=cap)
        self.assertEqual(c.complete("hello"), "hi")
        req = cap.requests[0]
        self.assertTrue(req.full_url.endswith("/chat/completions"))
        self.assertIn("integrate.api.nvidia.com", req.full_url)
        self.assertEqual(req.headers["Authorization"], "Bearer k")
        body = json.loads(req.data.decode())
        self.assertEqual(body["model"], NIM_DEFAULT_MODEL)
        self.assertEqual(body["messages"][-1]["content"], "hello")

    def test_openai_posts_to_api_openai_com(self):
        cap = _Capturing(_oa_payload("hi"))
        c = OpenAIClient("k", urlopen=cap)
        self.assertEqual(c.complete("hello"), "hi")
        req = cap.requests[0]
        self.assertTrue(req.full_url.startswith("https://api.openai.com/v1/"))
        body = json.loads(req.data.decode())
        self.assertEqual(body["model"], OPENAI_DEFAULT_MODEL)

    def test_meta_defaults_to_llama_70b_on_nim_endpoint(self):
        cap = _Capturing(_oa_payload("hi"))
        c = MetaClient("k", urlopen=cap)
        self.assertEqual(c.complete("hello"), "hi")
        req = cap.requests[0]
        self.assertIn("integrate.api.nvidia.com", req.full_url)
        body = json.loads(req.data.decode())
        self.assertEqual(body["model"], LLAMA_DEFAULT_MODEL)

    def test_non_200_raises(self):
        cap = _Capturing(_oa_payload("hi"))
        cap.payload = {}
        # Force a non-200 by swapping the response class behaviour.
        orig = cap.__call__

        def bad(req, timeout=None):
            return _FakeResp({}, status=500)
        cap.__call__ = bad
        c = OpenAIClient("k", urlopen=cap)
        with self.assertRaises(RuntimeError):
            c.complete("hello")


class TestClaudeClient(unittest.TestCase):
    def test_posts_messages_api_with_anthropic_headers(self):
        cap = _Capturing(_claude_payload("hello there"))
        c = ClaudeClient("k", urlopen=cap)
        self.assertEqual(c.complete("hello", system="be brief"), "hello there")
        req = cap.requests[0]
        self.assertTrue(req.full_url.endswith("/v1/messages"))
        # urllib capitalizes header names when the request is built.
        self.assertEqual(req.headers["X-api-key"], "k")
        self.assertIn("Anthropic-version", req.headers)
        body = json.loads(req.data.decode())
        self.assertEqual(body["model"], ANTHROPIC_DEFAULT_MODEL)
        self.assertEqual(body["system"], "be brief")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])

    def test_joins_text_blocks(self):
        cap = _Capturing({"content": [
            {"type": "text", "text": "a"},
            {"type": "tool_use", "id": "t1", "name": "x", "input": {}},
            {"type": "text", "text": "b"},
        ]})
        c = ClaudeClient("k", urlopen=cap)
        self.assertEqual(c.complete("hello"), "ab")

    def test_missing_key_raises(self):
        with self.assertRaises(ValueError):
            ClaudeClient("")


class TestCLI(unittest.TestCase):
    def test_provider_without_key_exits_2(self):
        rc = cli_main(["ask", "hi", "--provider", "openai"])
        self.assertEqual(rc, 2)

    def test_unknown_provider_exits_2(self):
        # argparse rejects an unknown choice with SystemExit(2).
        with self.assertRaises(SystemExit) as cm:
            cli_main(["ask", "hi", "--provider", "gemini"])
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
