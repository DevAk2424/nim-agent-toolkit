"""Tests for the NeMo Agent Toolkit integration (real nvidia-nat)."""
import unittest

from nat.cli.type_registry import GlobalTypeRegistry

from nim_agent.nat_tools import (
    NIM_AGENT_FUNCTIONS,
    CalculatorToolConfig,
    ConfigLookupToolConfig,
    DocSearchToolConfig,
    nim_llm_config_from_env,
)


class TestNatRegistration(unittest.TestCase):
    def test_all_three_tools_registered(self):
        registry = GlobalTypeRegistry.get()
        for config_type in NIM_AGENT_FUNCTIONS:
            info = registry.get_function(config_type)
            self.assertIs(info.config_type, config_type)

    def test_registered_type_names(self):
        # NAT namespaces function types by module: nim_agent/<name>.
        self.assertEqual(CalculatorToolConfig.full_type, "nim_agent/nim_agent_calculator")
        self.assertEqual(DocSearchToolConfig.full_type, "nim_agent/nim_agent_search_docs")
        self.assertEqual(ConfigLookupToolConfig.full_type, "nim_agent/nim_agent_lookup_config")


class TestNimLlmConfig(unittest.TestCase):
    def test_no_key_returns_none(self):
        self.assertIsNone(nim_llm_config_from_env(env={}))

    def test_with_key_builds_nim_config(self):
        cfg = nim_llm_config_from_env(env={"NVIDIA_API_KEY": "test-key"})
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.type, "nim")
        self.assertEqual(cfg.model_name, "nvidia/nemotron-3.5-lightning-30b-a3b")
        self.assertEqual(cfg.base_url, "https://integrate.api.nvidia.com/v1")

    def test_env_overrides(self):
        cfg = nim_llm_config_from_env(env={
            "NVIDIA_API_KEY": "k",
            "NIM_BASE_URL": "https://example.invalid/v1",
            "NIM_MODEL": "other/model",
        })
        self.assertEqual(cfg.base_url, "https://example.invalid/v1")
        self.assertEqual(cfg.model_name, "other/model")


if __name__ == "__main__":
    unittest.main()
