"""Tests for the NAT workflow function (nim_agent/nat_workflow.py).

All offline except the live `nat run` itself, which is recorded in the
README: registration and key resolution are unit-tested here, and the
answer path is tested with a stubbed agent (no network, no key).
"""
import asyncio
import unittest
from unittest.mock import patch

from nat.cli.type_registry import GlobalTypeRegistry

from nim_agent.agent import Answer
from nim_agent.nat_tools import NIM_AGENT_WORKFLOW
from nim_agent.nat_workflow import (
    NimAgentWorkflowConfig,
    _run_agent,
    nim_agent_workflow,
    resolve_nim_client,
)
from nim_agent.nat_tools import nim_llm_config_from_env


class _FakeBuilder:
    """Minimal stand-in for NAT's Builder: only get_llm_config."""

    def __init__(self, llm_config):
        self._llm_config = llm_config

    def get_llm_config(self, _name):
        return self._llm_config


class TestWorkflowRegistration(unittest.TestCase):
    def test_workflow_registered(self):
        registry = GlobalTypeRegistry.get()
        for config_type in NIM_AGENT_WORKFLOW:
            info = registry.get_function(config_type)
            self.assertIs(info.config_type, config_type)

    def test_registered_type_name(self):
        self.assertEqual(
            NimAgentWorkflowConfig.full_type, "nim_agent/nim_agent_workflow")

    def test_workflow_factory_yields_callable(self):
        # Drive the async-generator factory once: it must yield a
        # FunctionInfo whose callable answers (stubbed agent, no key
        # needed because the agent itself is stubbed, not the client).
        config = NimAgentWorkflowConfig(llm_name="nim_llm")
        builder = _FakeBuilder(nim_llm_config_from_env(
            env={"NVIDIA_API_KEY": "test-key"}))
        infos = []

        async def collect():
            # @register_function wraps the async generator in an
            # asynccontextmanager: entering it yields the FunctionInfo.
            async with nim_agent_workflow(config, builder) as info:
                infos.append(info)

        asyncio.run(collect())
        self.assertEqual(len(infos), 1)
        self.assertTrue(callable(infos[0].single_fn))


class TestResolveNimClient(unittest.TestCase):
    def test_key_from_config(self):
        cfg = nim_llm_config_from_env(env={"NVIDIA_API_KEY": "cfg-key"})
        client = resolve_nim_client(cfg, env={})
        self.assertEqual(client.api_key, "cfg-key")
        self.assertEqual(client.model, "nvidia/nemotron-3.5-lightning-30b-a3b")
        self.assertEqual(client.base_url, "https://integrate.api.nvidia.com/v1")

    def test_key_from_env_when_config_has_none(self):
        cfg = nim_llm_config_from_env(env={"NVIDIA_API_KEY": "k"})
        cfg.api_key = None
        client = resolve_nim_client(cfg, env={"NGC_API_KEY": "env-key"})
        self.assertEqual(client.api_key, "env-key")

    def test_no_key_raises(self):
        cfg = nim_llm_config_from_env(env={"NVIDIA_API_KEY": "k"})
        cfg.api_key = None
        with self.assertRaises(RuntimeError) as ctx:
            resolve_nim_client(cfg, env={})
        self.assertIn("NVIDIA_API_KEY", str(ctx.exception))

    def test_config_model_and_endpoint_win(self):
        cfg = nim_llm_config_from_env(env={
            "NVIDIA_API_KEY": "k",
            "NIM_BASE_URL": "https://example.invalid/v1",
            "NIM_MODEL": "other/model",
        })
        client = resolve_nim_client(cfg, env={})
        self.assertEqual(client.base_url, "https://example.invalid/v1")
        self.assertEqual(client.model, "other/model")


class TestRunAgentStubbed(unittest.TestCase):
    def test_answer_path_formats_text(self):
        config = NimAgentWorkflowConfig(llm_name="nim_llm")
        builder = _FakeBuilder(nim_llm_config_from_env(
            env={"NVIDIA_API_KEY": "test-key"}))
        fake_answer = Answer(
            text="The NIM endpoint URL is `https://integrate.api.nvidia.com/v1`.",
            source="nim", citations=["nim.md"],
            tool_calls=[{"tool": "search_docs", "args": {"query": "x"}}],
            latency_ms=1234.0)

        class FakeAgent:
            def __init__(self, docs_dir, llm=None, mode="nim", top_k=3):
                self.llm = llm
                self.mode = mode

            def ask(self, _question):
                return fake_answer

        with patch("nim_agent.nat_workflow.Agent", FakeAgent):
            out = asyncio.run(_run_agent(config, builder, "What is the NIM endpoint URL?"))
        self.assertIn("https://integrate.api.nvidia.com/v1", out)
        self.assertIn("Sources: nim.md", out)
        self.assertIn("[source: nim | latency: 1234.00 ms]", out)
        self.assertIn("tool: {'tool': 'search_docs'", out)

    def test_no_key_fails_loudly(self):
        config = NimAgentWorkflowConfig(llm_name="nim_llm")
        builder = _FakeBuilder(nim_llm_config_from_env(
            env={"NVIDIA_API_KEY": "k"}))
        # Blank the resolved config's key and the env: no key anywhere.
        builder._llm_config.api_key = None
        with patch.dict("os.environ", {}, clear=False):
            with patch("nim_agent.nat_workflow.os.environ", {}):
                with self.assertRaises(RuntimeError):
                    asyncio.run(_run_agent(config, builder, "hi"))


if __name__ == "__main__":
    unittest.main()
