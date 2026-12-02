"""LLM providers behind one small interface.

The agent talks to exactly one interface — ``LLMClient.complete(prompt,
system=None) -> str`` — and the model behind it is chosen by provider:

- ``nim`` (default) — NVIDIA NIM, OpenAI-compatible endpoint
  (``https://integrate.api.nvidia.com/v1``, model
  ``nvidia/nemotron-3.5-lightning-30b-a3b``, key from ``NVIDIA_API_KEY``).
- ``openai`` — OpenAI chat completions (``https://api.openai.com/v1``,
  model ``gpt-4o-mini``, key from ``OPENAI_API_KEY``).
- ``anthropic`` (alias ``claude``) — Anthropic Messages API
  (``https://api.anthropic.com/v1/messages``, model
  ``claude-sonnet-4-20250514``, key from ``ANTHROPIC_API_KEY``).
- ``meta`` (alias ``llama``) — Meta's Llama models through any
  OpenAI-compatible host (override with ``LLAMA_BASE_URL`` /
  ``LLAMA_MODEL``). Llama is open weights — there is no Meta-hosted
  API — so "meta" means "a Llama model served by a compatible host".
  Note: NIM no longer serves any Meta model (all EOL as of Dec 2026),
  so ``meta`` currently needs a host that still serves Llama, e.g.
  GitHub Models (``https://models.github.ai/inference``, model
  ``meta-llama/Llama-3.3-70B-Instruct``).
- ``cerebras`` — Cerebras Inference API (``https://api.cerebras.ai/v1``,
  model ``gpt-oss-120b``, key from ``CEREBRAS_API_KEY``). Verified
  live Dec 2026 on a free key: the account's model list is
  ``gpt-oss-120b`` and ``qwen-3.8-27b`` — no Llama, so Cerebras is
  a working provider, not a Llama host.

``make_client(provider)`` builds the configured provider (NIM by
default) or returns None when its key is missing, so callers can fall
back to the mock. The mock client below is a deterministic stand-in
used for offline tests and evals; every answer the agent returns is
tagged with its source (``mock`` | provider name | ``template``).
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Protocol

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
NIM_DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4o-mini"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_API_VERSION = "2023-06-01"
ANTHROPIC_DEFAULT_MODEL = "claude-sonnet-4-20250514"
LLAMA_DEFAULT_MODEL = "meta/llama-3.1-70b-instruct"
CEREBRAS_BASE_URL = "https://api.cerebras.ai/v1"
CEREBRAS_DEFAULT_MODEL = "gpt-oss-120b"


class LLMClient(Protocol):
    def complete(self, prompt: str, system: str | None = None) -> str:
        ...


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible chat client (NIM, OpenAI, Llama hosts).

    ``urlopen`` is injectable so tests can drive it without a network.
    """

    provider = "openai-compatible"

    def __init__(self, api_key, base_url, model, timeout=30, urlopen=None):
        if not api_key:
            raise ValueError(f"{self.provider} client requires an API key")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._urlopen = urlopen or urllib.request.urlopen

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            # 1500, not 500: reasoning models (e.g. Nemotron) spend most of
            # the budget on reasoning tokens (400+ on a short prompt) and
            # 500 truncates the answer to nothing, forcing the template
            # fallback. This is a ceiling, not a target.
            "max_tokens": 1500,
        }
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with self._urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(
                        f"{self.provider} API returned HTTP {resp.status}")
                payload = json.loads(resp.read().decode())
        except urllib.error.URLError as e:
            raise RuntimeError(f"{self.provider} API unreachable: {e}") from e
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(
                f"{self.provider} API returned a malformed response") from e
        return (text or "").strip()


class NIMClient(OpenAICompatibleClient):
    """NVIDIA NIM preset (default provider)."""

    provider = "nim"

    def __init__(self, api_key, base_url=NIM_BASE_URL,
                 model=NIM_DEFAULT_MODEL, timeout=30, urlopen=None):
        super().__init__(api_key, base_url, model, timeout, urlopen)

    @classmethod
    def from_env(cls, env=None):
        """Return a client iff a NIM key is configured, else None."""
        env = os.environ if env is None else env
        key = env.get("NVIDIA_API_KEY") or env.get("NGC_API_KEY")
        if not key:
            return None
        return cls(
            key,
            base_url=env.get("NIM_BASE_URL") or env.get("LLM_BASE_URL") or NIM_BASE_URL,
            model=env.get("NIM_MODEL") or env.get("LLM_MODEL") or NIM_DEFAULT_MODEL,
        )


class OpenAIClient(OpenAICompatibleClient):
    """OpenAI preset."""

    provider = "openai"

    def __init__(self, api_key, base_url=OPENAI_BASE_URL,
                 model=OPENAI_DEFAULT_MODEL, timeout=30, urlopen=None):
        super().__init__(api_key, base_url, model, timeout, urlopen)

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        key = env.get("OPENAI_API_KEY")
        if not key:
            return None
        return cls(
            key,
            base_url=env.get("OPENAI_BASE_URL") or env.get("LLM_BASE_URL") or OPENAI_BASE_URL,
            model=env.get("OPENAI_MODEL") or env.get("LLM_MODEL") or OPENAI_DEFAULT_MODEL,
        )


class MetaClient(OpenAICompatibleClient):
    """Meta Llama preset: a Llama model on an OpenAI-compatible host.

    Llama is open weights, so there is no Meta-hosted API to call —
    the host is any OpenAI-compatible endpoint serving a Llama model.
    NIM used to be that host, but every Meta model on NIM is EOL as
    of Dec 2026, so point ``LLAMA_BASE_URL`` at a host that still
    serves Llama (e.g. GitHub Models) and ``LLAMA_MODEL`` at its
    Llama model id. Key comes from ``LLAMA_API_KEY``.
    """

    provider = "meta"

    def __init__(self, api_key, base_url=NIM_BASE_URL,
                 model=LLAMA_DEFAULT_MODEL, timeout=30, urlopen=None):
        super().__init__(api_key, base_url, model, timeout, urlopen)

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        key = (env.get("LLAMA_API_KEY")
               or env.get("NVIDIA_API_KEY") or env.get("NGC_API_KEY"))
        if not key:
            return None
        return cls(
            key,
            base_url=env.get("LLAMA_BASE_URL") or env.get("LLM_BASE_URL") or NIM_BASE_URL,
            model=env.get("LLAMA_MODEL") or env.get("LLM_MODEL") or LLAMA_DEFAULT_MODEL,
        )


class CerebrasClient(OpenAICompatibleClient):
    """Cerebras Inference API preset.

    OpenAI-compatible endpoint (``https://api.cerebras.ai/v1``).
    Default model is ``gpt-oss-120b`` — verified live Dec 2026, it
    is the model this free key actually serves (the account's model
    list is ``gpt-oss-120b`` + ``qwen-3.8-27b``; no Llama). Key comes
    from ``CEREBRAS_API_KEY``.
    """

    provider = "cerebras"

    def __init__(self, api_key, base_url=CEREBRAS_BASE_URL,
                 model=CEREBRAS_DEFAULT_MODEL, timeout=30, urlopen=None):
        super().__init__(api_key, base_url, model, timeout, urlopen)

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        key = env.get("CEREBRAS_API_KEY")
        if not key:
            return None
        return cls(
            key,
            base_url=env.get("CEREBRAS_BASE_URL") or env.get("LLM_BASE_URL") or CEREBRAS_BASE_URL,
            model=env.get("CEREBRAS_MODEL") or env.get("LLM_MODEL") or CEREBRAS_DEFAULT_MODEL,
        )


class ClaudeClient:
    """Anthropic Messages API client (Claude).

    ``urlopen`` is injectable so tests can drive it without a network.
    """

    provider = "anthropic"

    def __init__(self, api_key, base_url=ANTHROPIC_BASE_URL,
                 model=ANTHROPIC_DEFAULT_MODEL, timeout=30, urlopen=None):
        if not api_key:
            raise ValueError("anthropic client requires an API key")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._urlopen = urlopen or urllib.request.urlopen

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        key = env.get("ANTHROPIC_API_KEY")
        if not key:
            return None
        return cls(
            key,
            base_url=env.get("ANTHROPIC_BASE_URL") or ANTHROPIC_BASE_URL,
            model=env.get("ANTHROPIC_MODEL") or env.get("LLM_MODEL") or ANTHROPIC_DEFAULT_MODEL,
        )

    def complete(self, prompt: str, system: str | None = None) -> str:
        body: dict = {
            "model": self.model,
            "max_tokens": 500,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            body["system"] = system
        req = urllib.request.Request(
            self.base_url + "/v1/messages",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": ANTHROPIC_API_VERSION,
            },
            method="POST",
        )
        try:
            with self._urlopen(req, timeout=self.timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(
                        f"anthropic API returned HTTP {resp.status}")
                payload = json.loads(resp.read().decode())
        except urllib.error.URLError as e:
            raise RuntimeError(f"anthropic API unreachable: {e}") from e
        try:
            parts = payload["content"]
            text = "".join(p.get("text", "") for p in parts
                           if p.get("type") == "text")
        except (KeyError, TypeError, AttributeError) as e:
            raise RuntimeError(
                "anthropic API returned a malformed response") from e
        return text.strip()


_PROVIDER_ALIASES = {
    "nim": "nim",
    "openai": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "meta": "meta",
    "llama": "meta",
    "cerebras": "cerebras",
}
_PROVIDER_CLASSES = {
    "nim": NIMClient,
    "openai": OpenAIClient,
    "anthropic": ClaudeClient,
    "meta": MetaClient,
    "cerebras": CerebrasClient,
}
_PROVIDER_KEY_HINTS = {
    "nim": "NVIDIA_API_KEY (or NGC_API_KEY)",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "meta": "LLAMA_API_KEY (or NVIDIA_API_KEY)",
    "cerebras": "CEREBRAS_API_KEY",
}


def make_client(provider=None, env=None, model=None, base_url=None):
    """Build the configured provider client, or None if its key is missing.

    ``provider`` is one of ``nim`` (default), ``openai``, ``anthropic``
    (alias ``claude``), ``meta`` (alias ``llama``), ``cerebras``; it
    defaults to the ``LLM_PROVIDER`` env var, then ``nim``. Raises
    ValueError on an unknown provider name.
    """
    env = os.environ if env is None else env
    name = (provider or env.get("LLM_PROVIDER") or "nim").lower()
    if name not in _PROVIDER_ALIASES:
        raise ValueError(
            f"unknown LLM provider {provider!r} "
            f"(want one of: nim, openai, anthropic, meta, cerebras)")
    name = _PROVIDER_ALIASES[name]
    client = _PROVIDER_CLASSES[name].from_env(env)
    if client is None:
        return None
    if model:
        client.model = model
    if base_url:
        client.base_url = base_url.rstrip("/")
    return client


# ---------------------------------------------------------------------------
# Mock client: deterministic stand-in. Understands the agent's two prompt
# kinds (marked "TASK: plan" / "TASK: synthesize") and nothing else.
# ---------------------------------------------------------------------------

_ARITH_RE = re.compile(r"\d[\d\s]*[+\-*/%]\s*[\d\s+\-*/%().]+")
_CONFIG_WORDS = ("rollout", "subscriber", "temperature", "top-k", "top k", "model")


class MockLLMClient:
    """Rule-based mock. Same prompts in, deterministic text out.

    - Plan prompts -> a JSON tool plan (calculator / lookup_config /
      search_docs / none), chosen by rules over the question.
    - Synthesis prompts -> a grounded summary built from the passages
      and tool observations embedded in the prompt.
    """

    def complete(self, prompt: str, system: str | None = None) -> str:
        if prompt.startswith("TASK: plan"):
            return self._plan(prompt)
        if prompt.startswith("TASK: synthesize"):
            return self._synthesize(prompt)
        return ""

    def _plan(self, prompt: str) -> str:
        question = _section(prompt, "Question:")
        if _ARITH_RE.search(question or ""):
            expr = _ARITH_RE.search(question).group(0).strip()
            return json.dumps({"tool": "calculator", "args": {"expression": expr}})
        q = (question or "").lower()
        if any(w in q for w in _CONFIG_WORDS):
            return json.dumps({"tool": "lookup_config", "args": {"key": question.strip()}})
        if "search:" in prompt.lower() or _section(prompt, "Passages:"):
            return json.dumps({"tool": "search_docs", "args": {"query": question.strip()}})
        return json.dumps({"tool": None, "args": {}})

    def _synthesize(self, prompt: str) -> str:
        question = _section(prompt, "Question:")
        passages = _section(prompt, "Passages:")
        observations = _section(prompt, "Tool observations:")
        text = grounded_summary(passages, observations, question)
        return text or "I don't know based on the provided documents."


_DOC_BLOCK_RE = re.compile(r"^\[([A-Za-z0-9_.\-]+\.md)\]")


def grounded_summary(passages: str, observations: str, question: str) -> str:
    """Merge passages + tool observations into one grounded summary.

    - Tool-result lines (calculator/lookup_config) pass through verbatim.
    - Document blocks (``[doc.md] ...``) are de-duplicated by doc id
      (search_docs observations repeat the retrieved passages) and
      reduced to the lines sharing a content word with the question.
    - A block with no matching line is kept whole: evidence is never
      silently dropped.
    """
    evidence = "\n".join(p for p in (passages, observations) if p)
    blocks: list[tuple[str | None, list[str]]] = []
    for line in evidence.splitlines():
        m = _DOC_BLOCK_RE.match(line)
        if m:
            blocks.append((m.group(1), [line]))
        elif line.startswith("TOOL: "):
            # A tool result is its own block, never part of a doc block.
            blocks.append((None, [line]))
        elif blocks:
            blocks[-1][1].append(line)
        elif line.strip():
            blocks.append((None, [line]))
    keywords = {t for t in re.findall(r"[a-z]{3,}", (question or "").lower())}
    seen: set[str] = set()
    has_tool_result = any(key is None for key, _ in blocks)
    out: list[str] = []
    for key, lines in blocks:
        if key is None:
            out.append("\n".join(lines))
            continue
        if key in seen:
            continue
        seen.add(key)
        kept: list[str] = [lines[0]]
        kept_idx: set[int] = {0}
        for i, line in enumerate(lines[1:], start=1):
            if keywords & set(re.findall(r"[a-z]{3,}", line.lower())):
                if i not in kept_idx:
                    kept.append(line)
                    kept_idx.add(i)
                # Sentence continuation: a matching line often wraps
                # onto the next one (e.g. "p50 20.5 ms" follows the
                # "flag-propagation latency" line) — keep it too,
                # without duplicating it when it matches on its own.
                if i + 1 < len(lines) and lines[i + 1].strip() and (i + 1) not in kept_idx:
                    kept.append(lines[i + 1])
                    kept_idx.add(i + 1)
        if len(kept) == 1:
            # No line in this doc matches the question. When a tool
            # already answered, the doc adds nothing — drop it. When
            # nothing else answered, keep the whole block: evidence is
            # never silently dropped.
            if has_tool_result:
                continue
            out.append("\n".join(lines))
        else:
            out.append("\n".join(kept))
    return "\n".join(b for b in out if b.strip())


def _section(prompt: str, header: str) -> str:
    """Return the text under a ``Header:`` line up to the next header."""
    lines = prompt.splitlines()
    out: list[str] = []
    capture = False
    for line in lines:
        if line.startswith(header):
            capture = True
            rest = line[len(header):].strip()
            if rest:
                out.append(rest)
            continue
        if capture:
            # Only the agent's own section headers end a section; a
            # document line ending in ":" (e.g. "Default configuration
            # values for this agent:") is content, not a header.
            if line.strip() in ("Question:", "Passages:", "Tool observations:"):
                break
            out.append(line)
    text = "\n".join(out).strip()
    # The agent writes "(none)" for an empty section; that is not content.
    return "" if text.lower() == "(none)" else text
