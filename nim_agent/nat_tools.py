"""NeMo Agent Toolkit integration: the agent's tools as real NAT functions.

The tool *logic* lives in :mod:`nim_agent.tools` (plain Python, tested
without the toolkit). This module registers the same tools with the
NeMo Agent Toolkit so a NAT workflow can discover and call them:

- each tool is a ``FunctionBaseConfig`` subclass with a ``name=...``
- each is registered with ``@register_function`` and yields a
  ``FunctionInfo.from_fn(...)`` — the same pattern NAT's own
  ``current_datetime`` tool uses (see ``nat/tool/datetime_tools.py``)
- the NIM LLM is exposed as the real NAT config type
  ``NIMModelConfig`` (name ``"nim"``) via :func:`nim_llm_config_from_env`

Importing this module registers the functions in NAT's global type
registry (``GlobalTypeRegistry``). No GPU and no API key are needed
to import or register — only to *run* the NIM LLM.
"""
from __future__ import annotations

import os
from pathlib import Path

from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from nat.llm.nim_llm import NIMModelConfig

from .llm import NIM_BASE_URL, NIM_DEFAULT_MODEL
from .nat_workflow import NimAgentWorkflowConfig  # noqa: F401  (registers the workflow function)
from .retriever import Retriever
from .tools import calculator, lookup_config, search_docs

_DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"

_retriever: Retriever | None = None


def _get_retriever() -> Retriever:
    global _retriever
    if _retriever is None:
        _retriever = Retriever(_DOCS_DIR)
    return _retriever


class CalculatorToolConfig(FunctionBaseConfig, name="nim_agent_calculator"):
    """Evaluate an arithmetic expression (numbers and + - * / % ** only)."""


class DocSearchToolConfig(FunctionBaseConfig, name="nim_agent_search_docs"):
    """Search the local document set and return relevant passages."""


class ConfigLookupToolConfig(FunctionBaseConfig, name="nim_agent_lookup_config"):
    """Look up one configuration value by key."""


@register_function(config_type=CalculatorToolConfig)
async def calculator_tool(_config: CalculatorToolConfig, _builder: Builder):
    async def _calc(expression: str) -> str:
        return calculator(expression)

    yield FunctionInfo.from_fn(
        _calc,
        description="Evaluate an arithmetic expression (numbers and + - * / % ** only).",
    )


@register_function(config_type=DocSearchToolConfig)
async def doc_search_tool(_config: DocSearchToolConfig, _builder: Builder):
    async def _search(query: str) -> str:
        hits = search_docs(query, _get_retriever(), k=3)
        return "\n".join(f"[{h.doc_id}] {h.text}" for h in hits) or "No relevant passages."

    yield FunctionInfo.from_fn(
        _search,
        description="Search the local document set and return the most relevant passages.",
    )


@register_function(config_type=ConfigLookupToolConfig)
async def config_lookup_tool(_config: ConfigLookupToolConfig, _builder: Builder):
    async def _lookup(key: str) -> str:
        try:
            return lookup_config(key)
        except KeyError as e:
            return str(e)

    yield FunctionInfo.from_fn(
        _lookup,
        description="Look up one configuration value by key (rollout %, model, temperature, ...).",
    )


def nim_llm_config_from_env(env=None) -> NIMModelConfig | None:
    """Build the real NAT ``NIMModelConfig`` from the environment.

    Returns None when no NVIDIA key is set — the caller (mock mode)
    then runs without an LLM. Never invents a key.
    """
    env = os.environ if env is None else env
    key = env.get("NVIDIA_API_KEY") or env.get("NGC_API_KEY")
    if not key:
        return None
    return NIMModelConfig(
        api_key=key,
        base_url=env.get("NIM_BASE_URL") or env.get("LLM_BASE_URL") or NIM_BASE_URL,
        model_name=env.get("NIM_MODEL") or env.get("LLM_MODEL") or NIM_DEFAULT_MODEL,
    )


#: The function config types this package registers with NAT.
NIM_AGENT_FUNCTIONS = (CalculatorToolConfig, DocSearchToolConfig, ConfigLookupToolConfig)

#: The workflow config type this package registers with NAT.
NIM_AGENT_WORKFLOW = (NimAgentWorkflowConfig,)
