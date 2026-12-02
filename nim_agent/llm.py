"""LLM clients: a real NVIDIA NIM client and a deterministic mock.

The two clients share one interface (``complete(prompt) -> str``) so the
agent loop is identical in both modes. The mock is NOT an LLM: it is a
rule-based stand-in that answers the agent's two prompt types (plan,
synthesize) deterministically, so the full agent runs offline with no
key and no network. Every answer the agent returns is tagged with its
source (``mock`` | ``nim`` | ``template``) — see ``agent.py``.

NIM preset (same as the feature-flag project's explainer):
- base URL ``https://integrate.api.nvidia.com/v1``
- model ``meta/llama-3.1-8b-instruct``
- key from ``NVIDIA_API_KEY`` (or ``NGC_API_KEY``)
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Protocol

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
NIM_DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"


class LLMClient(Protocol):
    def complete(self, prompt: str, system: str | None = None) -> str:
        ...


class NIMClient:
    """Minimal OpenAI-compatible chat client pointed at a NIM endpoint.

    ``urlopen`` is injectable so tests can drive it without a network.
    """

    def __init__(self, api_key, base_url=NIM_BASE_URL,
                 model=NIM_DEFAULT_MODEL, timeout=30, urlopen=None):
        if not api_key:
            raise ValueError("NIMClient requires an API key")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._urlopen = urlopen or urllib.request.urlopen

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

    def complete(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 500,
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
                    raise RuntimeError(f"NIM API returned HTTP {resp.status}")
                payload = json.loads(resp.read().decode())
        except urllib.error.URLError as e:
            raise RuntimeError(f"NIM API unreachable: {e}") from e
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError("NIM API returned a malformed response") from e
        return (text or "").strip()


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
