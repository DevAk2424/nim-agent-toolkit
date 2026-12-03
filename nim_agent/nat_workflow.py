"""The agent itself as a NAT workflow function, so ``nat run`` works.

Why this exists: NAT 1.9.0 ships no built-in ReAct agent type. Its own
workflow template uses ``_type: react_agent``, but that tag does not
validate against this install — the validator's discriminator lists no
such tag (verified 2026-12-02). The available workflow types are a
single chat completion (no tools) and the test-time-compute research
orchestrations (planner/scorer/selector machinery, the wrong shape for
a small RAG agent). So the workflow is the repo's own agent loop,
registered as a NAT function the same way the tools in
:mod:`nim_agent.nat_tools` are: a ``FunctionBaseConfig`` subclass plus
``@register_function`` yielding a ``FunctionInfo``.

The loop itself is unchanged (:class:`nim_agent.agent.Agent` —
retrieve -> plan -> tool -> synthesize). This module only adapts it to
NAT: the LLM comes from the workflow config's ``llm_name`` reference
(resolved through the builder, so the declared model and endpoint are
what actually runs), the key from the resolved config or the
environment, and the answer is returned as plain text for the console
front end. ``nat run`` needs a live key; without one the function
fails loudly instead of silently running in mock mode.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from pydantic import Field

from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.component_ref import LLMRef
from nat.data_models.function import FunctionBaseConfig

from .agent import Agent
from .llm import NIM_BASE_URL, NIM_DEFAULT_MODEL, NIMClient

_DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


class NimAgentWorkflowConfig(FunctionBaseConfig, name="nim_agent_workflow"):
    """Run the repo's RAG agent as a NAT workflow (``nat run``)."""

    llm_name: LLMRef = Field(
        default="nim_llm",
        description="The LLM in the workflow config to answer with.",
    )
    docs_path: str | None = Field(
        default=None,
        description="Document set to answer over (default: the repo docs/).",
    )
    top_k: int = Field(
        default=3,
        description="Passages retrieved per question.",
    )


def resolve_nim_client(llm_config, env=None) -> NIMClient:
    """Build the repo's NIM client from a resolved NAT LLM config.

    Model and endpoint come from the config; the key comes from the
    config when set, else from the environment. Raises RuntimeError
    when no key exists anywhere — ``nat run`` must not silently fall
    back to mock mode.
    """
    env = os.environ if env is None else env
    key = None
    api_key = getattr(llm_config, "api_key", None)
    if api_key is not None:
        key = api_key.get_secret_value() if hasattr(api_key, "get_secret_value") else api_key
    if not key:
        key = env.get("NVIDIA_API_KEY") or env.get("NGC_API_KEY")
    if not key:
        raise RuntimeError(
            "nat run needs a live NVIDIA key: set NVIDIA_API_KEY "
            "(or NGC_API_KEY) — a free key is enough, see "
            "https://build.nvidia.com. The workflow never runs in mock mode."
        )
    return NIMClient(
        key,
        base_url=getattr(llm_config, "base_url", None) or NIM_BASE_URL,
        model=getattr(llm_config, "model_name", None) or NIM_DEFAULT_MODEL,
    )


async def _run_agent(config: NimAgentWorkflowConfig, builder: Builder,
                     question: str) -> str:
    """Answer one question through the repo's agent; plain text out."""
    llm_config = builder.get_llm_config(config.llm_name)
    client = resolve_nim_client(llm_config)
    docs_dir = config.docs_path or str(_DOCS_DIR)
    agent = Agent(docs_dir, llm=client, mode="nim", top_k=config.top_k)
    ans = await asyncio.to_thread(agent.ask, question)
    lines = [ans.text]
    if ans.citations:
        lines.append("Sources: " + ", ".join(ans.citations))
    lines.append(f"[source: {ans.source} | latency: {ans.latency_ms:.2f} ms]")
    for call in ans.tool_calls:
        lines.append(f"  tool: {call}")
    return "\n".join(lines)


@register_function(config_type=NimAgentWorkflowConfig)
async def nim_agent_workflow(config: NimAgentWorkflowConfig, builder: Builder):
    async def _answer(question: str) -> str:
        return await _run_agent(config, builder, question)

    yield FunctionInfo.from_fn(
        _answer,
        description=(
            "Answer a question over the repo's local documents with the "
            "RAG agent (retrieve -> plan -> tool -> synthesize). "
            "Needs a live NVIDIA API key."
        ),
    )
