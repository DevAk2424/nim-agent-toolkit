# NIM Agent Toolkit — a small RAG agent (provider-agnostic LLM)

[![CI](https://github.com/DevAk2424/nim-agent-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/DevAk2424/nim-agent-toolkit/actions/workflows/ci.yml)

A small Python agent that answers questions over a local document set
using RAG, with real tool use (calculator, document search, config
lookup) and a groundedness eval harness. The model sits behind one
small interface (`LLMClient.complete`), so the agent **works with
NVIDIA NIM (the default), OpenAI, Claude (Anthropic), or Meta Llama** —
switch providers with `--provider` or `LLM_PROVIDER`, no code changes.
Built with the NeMo Agent Toolkit (`nvidia-nat`, CLI `nat`).

## Architecture

![Agent loop](docs/architecture/agent.svg)

![Provider layer](docs/architecture/providers.svg)

Every answer carries its `source` so mock/template output can never
pass as LLM output, and citations are computed by the agent from the
retrieval + tool results — not taken from LLM text. Unknown questions
get an explicit refusal ("I don't know based on the provided
documents.") instead of a hallucinated answer.

## Providers — one interface, NIM by default

`nim_agent/llm.py` defines a single interface (`complete(prompt,
system=None) -> str`) and one client per provider. The agent loop never
sees which model is behind it; `make_client(provider)` picks one.

| Provider | Default model | Endpoint | Key |
| -------- | ------------- | -------- | --- |
| `nim` (default) | `meta/llama-3.1-8b-instruct` | `https://integrate.api.nvidia.com/v1` (OpenAI-compatible) | `NVIDIA_API_KEY` (or `NGC_API_KEY`) |
| `openai` | `gpt-4o-mini` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `anthropic` (alias `claude`) | `claude-sonnet-4-20250514` | `https://api.anthropic.com/v1/messages` (Messages API) | `ANTHROPIC_API_KEY` |
| `meta` (alias `llama`) | `meta/llama-3.1-70b-instruct` | NIM's endpoint by default (OpenAI-compatible) | `LLAMA_API_KEY` (or `NVIDIA_API_KEY`) |

Notes:
- **Meta = Llama, not a Meta-hosted API.** Llama is open weights, so
  there is no Meta API to call — `meta` runs a Llama model on any
  OpenAI-compatible host (NIM by default; point `LLAMA_BASE_URL` at
  another host, `LLAMA_MODEL` at another Llama model).
- Override the model with `--model` / `LLM_MODEL` (or the
  per-provider `NIM_MODEL` / `OPENAI_MODEL` / `ANTHROPIC_MODEL` /
  `LLAMA_MODEL`), the endpoint with `--base-url` / `LLM_BASE_URL`.
- `LLM_PROVIDER` selects the provider for `Agent.from_env()`; the CLI
  and eval runner take `--provider`.

## NeMo Agent Toolkit integration (real, not a shim)

- `nvidia-nat` **1.9.0 is installed and imported in this sandbox**
  (Python 3.12, no GPU needed for the toolkit itself).
- The three tools are registered as real NAT functions in
  `nim_agent/nat_tools.py`: `FunctionBaseConfig` subclasses
  (`nim_agent/nim_agent_calculator`, `nim_agent/nim_agent_search_docs`,
  `nim_agent/nim_agent_lookup_config`) with `@register_function`,
  following the same pattern as NAT's own `current_datetime` tool.
  Verified by `tests/test_nat_tools.py` (registry lookup succeeds).
- The NIM LLM is the real NAT config type `NIMModelConfig`
  (name `"nim"`, `nat.llm.nim_llm`), built from env vars by
  `nim_llm_config_from_env()` — verified by tests, no key invented.
- `workflow.yml` wires the same NIM model + tools for `nat run`.
  Status: **validated** — `nat validate --config_file workflow.yml`
  passes ("Configuration file is valid!", 3 functions, 1 LLM), but
  only after the package is installed as a NAT plugin, because NAT
  discovers components from installed packages via entry points:
  `pip install -e .` registers it (see `pyproject.toml`, group
  `nat.components`). No ReAct agent provider was needed for
  validation — this config declares components only, no
  workflow/agent section, so `nat run` end-to-end is still untested
  (it would need an agent workflow plus a live key).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # nvidia-nat>=1.9

# Mock mode (default): offline, deterministic, no key, no GPU
python -m nim_agent ask "What is the NIM endpoint URL?" --trace
python -m nim_agent ask "What is 17 * 24 + 3?"

# Live NIM mode (default provider): needs an NVIDIA API key
export NVIDIA_API_KEY=<your key>   # or NGC_API_KEY
python -m nim_agent ask "What is the NIM endpoint URL?" --nim --trace

# Any provider: --provider nim | openai | anthropic | meta
export OPENAI_API_KEY=<your key>
python -m nim_agent ask "What is the NIM endpoint URL?" --provider openai --trace
export ANTHROPIC_API_KEY=<your key>
python -m nim_agent ask "What is the NIM endpoint URL?" --provider anthropic --trace

# Evals (mock by default; --provider for live)
python evals/run_evals.py
python evals/run_evals.py --nim
python evals/run_evals.py --provider openai
```

## Tools

| Tool | What it does |
| ---- | ------------ |
| `calculator` | Safe arithmetic (`ast`-based; numbers and `+ - * / % **` only — no names, calls, or attribute access). |
| `search_docs` | TF-IDF/cosine retrieval over `docs/` (stdlib, no embeddings, no vector store). One passage per heading section. |
| `lookup_config` | Key/value config store (rollout %, model, temperature, ...). Unknown keys raise instead of inventing a value. |

## What is verified where (2026-12-02, sandbox, no GPU, no NVIDIA key)

| Claim | Evidence |
| ----- | -------- |
| Unit tests pass | **54 tests, 0 failures** — `python -m unittest discover -s tests` (0.025 s). Covers retriever, tools, agent loop (mock), NAT registration, eval harness, and the provider layer (factory selection, each provider's request shape — URL, headers, model, body — and Claude's response parsing, all with an injected transport, no network). |
| Evals pass in mock mode | **8/8 cases** — `python evals/run_evals.py` (latency p50 0.26 ms). Cases: NIM endpoint, NIM model, calculator (411), config rollout (50%), flag-propagation p50 (20.5 ms), SSE fan-out (50 subs, 0 misses), refusal on an unknown question, NAT install command. Each case checks expected facts present, forbidden strings absent, expected tool used, expected citations. |
| `nvidia-nat` 1.9.0 installs & imports | `pip install nvidia-nat` succeeded in the sandbox venv; `nat --help` and `nat.builder` / `nat.data_models` import cleanly. |
| Tools registered with NAT | `GlobalTypeRegistry.get().get_function(...)` resolves all three config types (test in `tests/test_nat_tools.py`). |
| NIM config builds from env | `nim_llm_config_from_env()` returns a `NIMModelConfig` (type `nim`, model `meta/llama-3.1-8b-instruct`, base `https://integrate.api.nvidia.com/v1`) with a key, `None` without one. The HTTP client is exercised with an injected transport in tests (no network). |
| `workflow.yml` validates | **`nat validate --config_file workflow.yml` passes** (after `pip install -e .` registers the `nat.components` entry point) — "Configuration file is valid!", 3 functions, 1 LLM. One harmless warning at validate time: NAT's own bundled `nat.tool` plugin fails to import (needs `langchain_core`, not installed); it does not block validation. |

## What needs a real key / GPU (not verified here)

- **Live provider calls**: `--nim` / `--provider openai|anthropic|meta`
  need that provider's key (`NVIDIA_API_KEY`, `OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, or `LLAMA_API_KEY`). No key exists in this
  sandbox and none was invented; the live paths are implemented but
  **untested live** — what the tests prove is that each client builds
  the correct request and parses its provider's response format
  (injected transport, no network).
- **`nat run --config_file workflow.yml`**: untested — the config
  declares components only (no workflow/agent section), so an
  end-to-end run would need an agent workflow (e.g. a ReAct provider
  from a framework plugin such as `nvidia-nat[langchain]`) plus a
  live key. Validation of the config itself passes (see above).
- No GPU is needed anywhere in this project: the toolkit runs
  CPU-only, the mock runs offline, and NIM is a hosted API.

## Layout

```
nim_agent/
  agent.py       retrieve -> plan -> tool -> synthesize; Answer w/ source + citations
  llm.py         one LLMClient interface + providers (nim default, openai, anthropic, meta) + MockLLMClient
  retriever.py   TF-IDF/cosine over docs/ (stdlib)
  tools.py       calculator, search_docs, lookup_config (plain Python)
  nat_tools.py   the same tools as real NAT @register_function functions + NIMModelConfig
  cli.py         python -m nim_agent ask "..." [--provider nim|openai|anthropic|meta] [--trace]
docs/            6 short docs (NIM, NAT, feature flags, SSE, evals, config)
evals/           cases.json (8 cases) + run_evals.py
tests/           54 unit tests (unittest, stdlib)
workflow.yml     NAT config (validated: `nat validate` passes, see above)
pyproject.toml   packaging + NAT plugin entry point (`nat.components`)
```
