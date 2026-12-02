"""The agent's tools: plain-Python implementations.

Each tool is a small, deterministic function with no network and no LLM.
The same implementations are wrapped as NeMo Agent Toolkit functions in
``nim_agent.nat_tools`` — the logic lives here so it can be tested
without importing the toolkit.
"""
from __future__ import annotations

import ast
import operator

from .retriever import Passage, Retriever

# ---------------------------------------------------------------------------
# calculator: safe arithmetic (ast-based, no eval of arbitrary code)
# ---------------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError(f"unsupported expression: {ast.dump(node)}")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression like ``17 * 24 + 3``.

    Only numbers and + - * / % ** ( ) are allowed. Anything else raises
    ValueError — no names, no calls, no attribute access.
    """
    expr = (expression or "").strip()
    if not expr or len(expr) > 200:
        raise ValueError("empty or too-long expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"invalid expression: {e}") from e
    result = _eval(tree)
    if result == int(result) and abs(result) < 1e15:
        return str(int(result))
    return str(round(result, 6))


# ---------------------------------------------------------------------------
# search_docs: RAG retrieval over the local docs corpus
# ---------------------------------------------------------------------------

def search_docs(query: str, retriever: Retriever, k: int = 3) -> list[Passage]:
    """Retrieve the top-k passages for a question. Returns [] when the
    corpus has nothing relevant — callers treat that as 'unknown'."""
    return retriever.search(query, k=k)


# ---------------------------------------------------------------------------
# lookup_config: small key/value config store (values also live in docs)
# ---------------------------------------------------------------------------

CONFIG = {
    "default_rollout_percentage": "50%",
    "proposed_rollout_percentage": "75%",
    "max_sse_subscribers": "50",
    "default_nim_model": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "default_temperature": "0.2",
    "retrieval_top_k": "3",
}

_CONFIG_ALIASES = {
    "default rollout": "default_rollout_percentage",
    "default rollout percentage": "default_rollout_percentage",
    "proposed rollout": "proposed_rollout_percentage",
    "proposed rollout percentage": "proposed_rollout_percentage",
    "max subscribers": "max_sse_subscribers",
    "max sse subscribers": "max_sse_subscribers",
    "default model": "default_nim_model",
    "nim model": "default_nim_model",
    "temperature": "default_temperature",
    "top k": "retrieval_top_k",
    "top-k": "retrieval_top_k",
}


def lookup_config(key: str) -> str:
    """Look up one config value by key or alias. Raises KeyError for an
    unknown key — the agent reports that instead of inventing a value."""
    norm = (key or "").strip().lower().replace("_", " ")
    lookup = _CONFIG_ALIASES.get(norm) or norm.replace(" ", "_")
    if lookup in CONFIG:
        return CONFIG[lookup]
    raise KeyError(f"unknown config key: {key!r}")


def extract_config_key(question: str) -> str | None:
    """Find a known config key inside a natural-language question.

    Scans for alias phrases ("default rollout", "max subscribers", ...)
    and returns the canonical key, or None when the question is not
    about a known config value."""
    q = (question or "").lower()
    for alias, key in sorted(_CONFIG_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in q:
            return key
    return None


TOOLS = {
    "calculator": {
        "description": "Evaluate an arithmetic expression (numbers and + - * / % ** only).",
        "function": calculator,
    },
    "search_docs": {
        "description": "Search the local document set and return the most relevant passages.",
        "function": search_docs,
    },
    "lookup_config": {
        "description": "Look up one configuration value by key (rollout %, model, temperature, ...).",
        "function": lookup_config,
    },
}
