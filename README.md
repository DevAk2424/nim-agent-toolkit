# NIM Agent Toolkit — a small RAG agent (provider-agnostic LLM)

[![CI](https://github.com/DevAk2424/nim-agent-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/DevAk2424/nim-agent-toolkit/actions/workflows/ci.yml)

A small Python agent that answers questions over a local document set
using RAG, with real tool use (calculator, document search, config
lookup) and a groundedness eval harness. The model sits behind one
small interface (`LLMClient.complete`), so the agent works with
NVIDIA NIM (the default), OpenAI, Claude (Anthropic), Cerebras, or
Meta Llama — switch providers with `--provider` or `LLM_PROVIDER`,
no code changes. Built with the NeMo Agent Toolkit (`nvidia-nat`,
CLI `nat`).

Every answer carries its `source` so mock/template output can never
pass as LLM output, and citations are computed by the agent from the
retrieval + tool results — not taken from LLM text. Unknown questions
get an explicit refusal ("I don't know based on the provided
documents.") instead of a hallucinated answer.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # nvidia-nat>=1.9

# Mock mode (default): offline, deterministic, no key, no GPU
python -m nim_agent ask "What is the NIM endpoint URL?" --trace
python -m nim_agent ask "What is 17 * 24 + 3?"

# Live NIM (default provider): set NVIDIA_API_KEY first
export NVIDIA_API_KEY=<your key>   # or NGC_API_KEY
python -m nim_agent ask "What is the NIM endpoint URL?" --nim --trace

# Any provider: --provider nim | openai | anthropic | cerebras | meta
export CEREBRAS_API_KEY=<your key>
python -m nim_agent ask "What is the NIM endpoint URL?" --provider cerebras --trace

# Evals (mock by default; --provider for live)
python evals/run_evals.py
python evals/run_evals.py --nim
python evals/run_evals.py --provider cerebras   # pace it, free tier 429s on bursts
```

## Results (2026-12-02, no GPU)

| Check | Result |
| ----- | ------ |
| Unit tests | **68 pass, 0 fail** — `python -m unittest discover -s tests` |
| Evals, mock mode | **8/8** — p50 0.26 ms |
| Evals, live on NIM | **8/8** — p50 13.0 s; 7 of 8 answers model-synthesized |
| Evals, live on Cerebras | **7/8** — p50 686 ms; the one miss is a tool choice, not a wrong answer |
| `nat validate` | **Passes** — workflow `nim_agent_workflow`, 3 functions, 1 LLM |
| `nat run` | **Works live** — answers end-to-end in ~19 s |

Full verification log — verbatim outputs, per-case tables, and what
the live runs caught: [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Architecture

![Agent loop](docs/architecture/agent.svg)

![Provider layer](docs/architecture/providers.svg)

## Providers — one interface, NIM by default

`nim_agent/llm.py` defines a single interface (`complete(prompt,
system=None) -> str`) and one client per provider. The agent loop never
sees which model is behind it; `make_client(provider)` picks one.

| Provider | Default model | Endpoint | Key |
| -------- | ------------- | -------- | --- |
| `nim` (default) | `nvidia/nemotron-3.5-lightning-30b-a3b` | `https://integrate.api.nvidia.com/v1` (OpenAI-compatible) | `NVIDIA_API_KEY` (or `NGC_API_KEY`) |
| `openai` | `gpt-4o-mini` | `https://api.openai.com/v1` | `OPENAI_API_KEY` |
| `anthropic` (alias `claude`) | `claude-sonnet-4-20250514` | `https://api.anthropic.com/v1/messages` (Messages API) | `ANTHROPIC_API_KEY` |
| `cerebras` | `gpt-oss-120b` | `https://api.cerebras.ai/v1` (OpenAI-compatible) | `CEREBRAS_API_KEY` |
| `meta` (alias `llama`) | `meta/llama-3.1-70b-instruct` | NIM's endpoint by default (OpenAI-compatible) | `LLAMA_API_KEY` (or `NVIDIA_API_KEY`) |

Notes:
- **Meta = Llama, not a Meta-hosted API.** Llama is open weights, so
  there is no Meta API to call — `meta` runs a Llama model on any
  OpenAI-compatible host (NIM by default; point `LLAMA_BASE_URL` at
  another host, `LLAMA_MODEL` at another Llama model). As of Dec 2026
  NIM serves no Meta model (all EOL), so `meta` needs a host that
  still serves Llama — GitHub Models serves `Llama-3.3-70B-Instruct`
  free (15 RPM / 150 per day). Cerebras is NOT a Llama host: a free
  Cerebras key serves `gpt-oss-120b` + `qwen-3.8-27b` only, which is
  why it is its own provider instead.
- Override the model with `--model` / `LLM_MODEL` (or the
  per-provider `NIM_MODEL` / `OPENAI_MODEL` / `ANTHROPIC_MODEL` /
  `LLAMA_MODEL` / `CEREBRAS_MODEL`), the endpoint with `--base-url` / `LLM_BASE_URL`.
- `LLM_PROVIDER` selects the provider for `Agent.from_env()`; the CLI
  and eval runner take `--provider`.

## NeMo Agent Toolkit integration (real, not a shim)

- `nvidia-nat` 1.9.0 (Python 3.12, no GPU needed for the toolkit itself).
- The three tools are registered as real NAT functions in
  `nim_agent/nat_tools.py`: `FunctionBaseConfig` subclasses
  (`nim_agent/nim_agent_calculator`, `nim_agent/nim_agent_search_docs`,
  `nim_agent/nim_agent_lookup_config`) with `@register_function`,
  following the same pattern as NAT's own `current_datetime` tool.
  Verified by `tests/test_nat_tools.py` (registry lookup succeeds).
- The NIM LLM is the real NAT config type `NIMModelConfig`
  (name `"nim"`, `nat.llm.nim_llm`), built from env vars by
  `nim_llm_config_from_env()` — verified by tests.
- `workflow.yml` wires the same NIM model + tools for `nat run`.
  Status: **validated and run live** — `nat validate` passes
  ("Configuration file is valid!", workflow type `nim_agent_workflow`,
  3 functions, 1 LLM), and `nat run --config_file workflow.yml
  --input "What is the NIM endpoint URL?"` answers end-to-end (see
  docs/VERIFICATION.md). There is no built-in `react_agent` type in
  NAT 1.9.0 — the template's `react_agent` tag does not validate —
  so the workflow is the repo's own agent loop registered as a NAT
  function (`nim_agent/nat_workflow.py`, type
  `nim_agent/nim_agent_workflow`), the same pattern as the tools. It
  needs a live key; without one it fails loudly instead of silently
  running in mock mode. Install the package as a NAT plugin first
  (`pip install -e .`), because NAT discovers components from
  installed packages via entry points (`pyproject.toml`, group
  `nat.components`).

## Tools

| Tool | What it does |
| ---- | ------------ |
| `calculator` | Safe arithmetic (`ast`-based; numbers and `+ - * / % **` only — no names, calls, or attribute access). |
| `search_docs` | TF-IDF/cosine retrieval over `docs/` (stdlib, no embeddings, no vector store). One passage per heading section. |
| `lookup_config` | Key/value config store (rollout %, model, temperature, ...). Unknown keys raise instead of inventing a value. |

## What needs a key (not verified here)

- **Live OpenAI / Claude / Meta calls**: `--provider
  openai|anthropic|meta` need that provider's key (`OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, or `LLAMA_API_KEY`). Those live paths are
  implemented but **untested live** — what the tests prove is that
  each client builds the correct request and parses its provider's
  response format (injected transport, no network). **Live NIM and
  live Cerebras are verified** (see docs/VERIFICATION.md). `meta`
  additionally needs a host that still serves Llama (NIM no longer
  does — see the Providers notes).
- **`nat run --config_file workflow.yml`**: verified live 2026-12-02
  (see docs/VERIFICATION.md) — the workflow is the repo's own agent
  loop registered as a NAT function (`nim_agent_workflow`); it needs
  a live NVIDIA key and fails loudly without one.
- No GPU is needed anywhere in this project: the toolkit runs
  CPU-only, the mock runs offline, and NIM is a hosted API.

## Layout

```
nim_agent/
  agent.py       retrieve -> plan -> tool -> synthesize; Answer w/ source + citations
  llm.py         one LLMClient interface + providers (nim default, openai, anthropic, cerebras, meta) + MockLLMClient
  retriever.py   TF-IDF/cosine over docs/ (stdlib)
  tools.py       calculator, search_docs, lookup_config (plain Python)
  nat_tools.py   the same tools as real NAT @register_function functions + NIMModelConfig
  nat_workflow.py  the agent loop as a NAT function (nim_agent_workflow) for `nat run`
  cli.py         python -m nim_agent ask "..." [--provider nim|openai|anthropic|cerebras|meta] [--trace]
docs/            6 short docs (NIM, NAT, feature flags, SSE, evals, config)
docs/VERIFICATION.md  full verification log (live runs, verbatim outputs)
evals/           cases.json (8 cases) + run_evals.py
tests/           68 unit tests (unittest, stdlib)
workflow.yml     NAT config (validated + run live, see docs/VERIFICATION.md)
pyproject.toml   packaging + NAT plugin entry point (`nat.components`)
```
