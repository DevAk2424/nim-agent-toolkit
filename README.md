# NIM Agent Toolkit — a small RAG agent (provider-agnostic LLM)

[![CI](https://github.com/DevAk2424/nim-agent-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/DevAk2424/nim-agent-toolkit/actions/workflows/ci.yml)

A small Python agent that answers questions over a local document set
using RAG, with real tool use (calculator, document search, config
lookup) and a groundedness eval harness. The model sits behind one
small interface (`LLMClient.complete`), so the agent **works with
NVIDIA NIM (the default), OpenAI, Claude (Anthropic), Cerebras, or
Meta Llama** — switch providers with `--provider` or `LLM_PROVIDER`,
no code changes. Built with the NeMo Agent Toolkit (`nvidia-nat`,
CLI `nat`).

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
  Status: **validated and run live** — `nat validate --config_file
  workflow.yml` passes ("Configuration file is valid!", workflow type
  `nim_agent_workflow`, 3 functions, 1 LLM), and `nat run
  --config_file workflow.yml --input "What is the NIM endpoint URL?"`
  answers end-to-end (see the "nat run" section below). There is no
  built-in `react_agent` type in NAT 1.9.0 as installed — the template's
  `react_agent` tag does not validate — so the workflow is the repo's
  own agent loop registered as a NAT function
  (`nim_agent/nat_workflow.py`, type `nim_agent/nim_agent_workflow`),
  the same pattern as the tools. It needs a live key; without one it
  fails loudly instead of silently running in mock mode. The package
  must be installed as a NAT plugin first (`pip install -e .`), because
  NAT discovers components from installed packages via entry points
  (`pyproject.toml`, group `nat.components`).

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
python evals/run_evals.py --provider cerebras   # needs CEREBRAS_API_KEY; pace it, free tier 429s on bursts
python evals/run_evals.py --provider openai
```

## Tools

| Tool | What it does |
| ---- | ------------ |
| `calculator` | Safe arithmetic (`ast`-based; numbers and `+ - * / % **` only — no names, calls, or attribute access). |
| `search_docs` | TF-IDF/cosine retrieval over `docs/` (stdlib, no embeddings, no vector store). One passage per heading section. |
| `lookup_config` | Key/value config store (rollout %, model, temperature, ...). Unknown keys raise instead of inventing a value. |

## What is verified where (2026-12-02, sandbox, no GPU)

| Claim | Evidence |
| ----- | -------- |
| Unit tests pass | **68 tests, 0 failures** — `python -m unittest discover -s tests` (0.03 s). Covers retriever, tools, agent loop (mock), NAT registration, eval harness, and the provider layer (factory selection, each provider's request shape — URL, headers, model, body — and Claude's response parsing, all with an injected transport, no network). |
| Evals pass in mock mode | **8/8 cases** — `python evals/run_evals.py` (latency p50 0.26 ms). Cases: NIM endpoint, NIM model, calculator (411), config rollout (50%), flag-propagation p50 (20.5 ms), SSE fan-out (50 subs, 0 misses), refusal on an unknown question, NAT install command. Each case checks expected facts present, forbidden strings absent, expected tool used, expected citations. |
| Evals pass LIVE on NIM | **8/8 cases** — live run 2026-12-02 (latency p50 13.0 s; per-case table in the Live NIM run section below). 7 of 8 answers synthesized by the model (`source=nim`); the refusal case answers from the template by design (nothing retrieved, no tool answered — the refusal path). |
| Evals pass LIVE on Cerebras | **7/8 cases** — live run 2026-12-02 (latency p50 686 ms; per-case table in the Live Cerebras run section below). 3 of 8 answers synthesized by the model (`source=cerebras`); the one failure is a tool-choice divergence, not a wrong answer. |
| `nvidia-nat` 1.9.0 installs & imports | `pip install nvidia-nat` succeeded in the sandbox venv; `nat --help` and `nat.builder` / `nat.data_models` import cleanly. |
| Tools registered with NAT | `GlobalTypeRegistry.get().get_function(...)` resolves all three config types (test in `tests/test_nat_tools.py`). |
| NIM config builds from env | `nim_llm_config_from_env()` returns a `NIMModelConfig` (type `nim`, model `nvidia/nemotron-3.5-lightning-30b-a3b`, base `https://integrate.api.nvidia.com/v1`) with a key, `None` without one. The HTTP client is exercised with an injected transport in tests (no network). |
| `workflow.yml` validates | **`nat validate --config_file workflow.yml` passes** (after `pip install -e .` registers the `nat.components` entry point) — "Configuration file is valid!", 3 functions, 1 LLM. One harmless warning at validate time: NAT's own bundled `nat.tool` plugin fails to import (needs `langchain_core`, not installed); it does not block validation. |
| `nat run` works live | **`nat run --config_file workflow.yml --input "What is the NIM endpoint URL?"` answers end-to-end** — live run 2026-12-02, ~19 s, verbatim output in the "nat run" section below. Workflow type `nim_agent_workflow`, 3 functions, 1 LLM. |

## Live NIM run (2026-12-02) — real output, not mock

The key lives in the Secure Vault (connector `custom.nvidia-nim`), never
in this repo; the live run uses the repo's injectable `urlopen`
transport with the credential applied by the connector, so no key ever
touches a file or an environment variable here.

One live question, verbatim:

```
Q: What is the NIM endpoint URL?
A: The NIM endpoint URL is `https://integrate.api.nvidia.com/v1`. [nim.md]
Sources: config.md, nat.md, nim.md
[source: nim | latency: 15904.76 ms]
  tool: {'tool': 'search_docs', 'args': {'query': 'What is the NIM endpoint URL?'},
         'result': ['nim.md', 'nat.md', 'config.md']}
```

Live evals (`python evals/run_evals.py --nim`, same 8 cases):

| Case | Result | Latency | Source |
| ---- | ------ | ------- | ------ |
| nim-endpoint | PASS | 13018 ms | nim |
| nim-model | PASS | 13021 ms | nim |
| calculator | PASS | 17170 ms | nim |
| config-rollout | PASS | 10438 ms | nim |
| flag-p50 | PASS | 13884 ms | nim |
| sse-fanout | PASS | 14096 ms | nim |
| refusal-unknown | PASS | 11605 ms | template (refusal path, by design) |
| nat-install | PASS | 12990 ms | nim |

**8/8 passed (mode=nim, latency p50 13021 ms).**

Two things the live run caught that the mock never could:

- **The old default model is dead.** `meta/llama-3.1-8b-instruct`
  returns HTTP 410: *"The model 'meta/llama-3.1-8b-instruct' has
  reached its end of life on 2026-08-26T09:00:00Z and is no longer
  available."* `GET /v1/models` lists 31 models with **no Meta Llama
  instruct model at all**. The new default is
  `nvidia/nemotron-3.5-lightning-30b-a3b` — NVIDIA's own model,
  verified live: a plan call takes ~2.7 s and returns the exact JSON
  schema the agent expects. (Also probed live: `google/gemma-3-12b-it`
  and `google/gemma-3-4b-it` 404 for this account; `z-ai/glm-5.3-flash`
  timed out at 45 s; `minimaxai/minimax-m3.1-flash`,
  `mistralai/mistral-large-4-1t-a52b`, and `moonshotai/kimi-k3.1-pro`
  answer but are slower or use a non-standard plan format.)
  Consequence for the `meta` provider: no Meta Llama model is
  currently served on NIM's endpoint, so `meta` needs `LLAMA_BASE_URL`
  / `LLAMA_MODEL` pointed at a host that serves Llama.
- **Reasoning models eat the token budget.** The first live run
  (max_tokens 500) also passed 8/8 (p50 7.1 s) — but 6 of 8 syntheses
  fell back to the template: the model spends 400+ of the 500 tokens
  on reasoning and the answer gets truncated to nothing. The client
  now caps at 1500 tokens (a ceiling, not a target); the re-run above
  has 7 of 8 answers synthesized by the model. Latency went up with
  it (p50 7.1 s → 13.0 s) — the honest trade.

## nat run (2026-12-02) — live end-to-end

`nat run` needs a workflow section, and NAT 1.9.0 ships no built-in
ReAct agent type — the `react_agent` tag in NAT's own workflow
template does not validate against this install. So the workflow is
the repo's own agent loop registered as a NAT function
(`nim_agent/nat_workflow.py`, type `nim_agent/nim_agent_workflow`):
the LLM comes from the config's `llm_name` reference, the key from the
resolved config or the environment, and the answer returns as plain
text. Without a key it fails loudly instead of silently running in
mock mode.

```bash
pip install -e .   # registers the package as a NAT plugin
NVIDIA_API_KEY=<key> nat run --config_file workflow.yml \
    --input "What is the NIM endpoint URL?"
```

Verbatim output (live run 2026-12-02, ~19 s):

```
Workflow Result:
The NIM endpoint URL is `https://integrate.api.nvidia.com/v1`, as specified in the NVIDIA NIM passage [nim.md].
Sources: config.md, nat.md, nim.md
[source: nim | latency: 19068.66 ms]
  tool: {'tool': 'search_docs', 'args': {'query': 'What is the NIM endpoint URL?'}, 'result': ['nim.md', 'nat.md', 'config.md']}
```

The same question through `python -m nim_agent ask` gives the same
answer; `nat run` proves the NAT config itself is runnable, not just
valid.

## Live Cerebras run (2026-12-02) — real output, not mock

Cerebras is the second live provider, added because the free Llama
hosts kept disappearing: NIM retired every Meta model, Groq moved
Llama to enterprise-only, and a free Cerebras key serves only
`gpt-oss-120b` + `qwen-3.8-27b`. The default model is `gpt-oss-120b`
(the model the key actually serves). The key is stored in the
`custom.cerebras` vault connector (never in this repo); set
`CEREBRAS_API_KEY` to use the provider locally instead.

One live question, verbatim:

```
Q: What is the NIM endpoint URL?
A: The NIM endpoint URL is `https://integrate.api.nvidia.com/v1`【nim.md】
Sources: config.md, nat.md, nim.md
[source: cerebras | latency: 950.16 ms]
```

Live evals (same 8 cases, paced — see the rate-limit note below):

| Case | Result | Latency | Source |
| ---- | ------ | ------- | ------ |
| nim-endpoint | FAIL | 1113 ms | cerebras |
| nim-model | PASS | 686 ms | cerebras |
| calculator | PASS | 1023 ms | cerebras |
| config-rollout | PASS | 615 ms | template |
| flag-p50 | PASS | 1037 ms | template |
| sse-fanout | PASS | 680 ms | template |
| refusal-unknown | PASS | 438 ms | template (refusal path, by design) |
| nat-install | PASS | 606 ms | cerebras |

**7/8 passed (mode=cerebras, latency p50 686 ms).**

Two honest notes on that result:

- **The one failure is a tool choice, not a wrong answer.** On
  nim-endpoint the model answered correctly from the retrieved
  passages (`source=cerebras`, endpoint URL present) but skipped the
  `search_docs` tool the case expects — the passages already
  answered the question, so it planned `{"tool": null}`. The mock
  routes that question to `search_docs`; the live model does not.
  The eval expectation was left as-is rather than weakened to fit
  one model's routing.
- **The free tier rate-limits mid-run.** The first unpaced run hit
  HTTP 429 ("Requests per minute limit exceeded") after a handful of
  calls and every case fell back to the template (still 8/8, but
  proving nothing live). The run above was paced (65 s settle, 8 s
  between cases) and still lost the last four syntheses to the
  limit — the agent falls back to the template instead of failing,
  which is the design, but a live Cerebras eval run needs pacing and
  still may not stay fully live. Cerebras is the fastest provider
  here (p50 686 ms vs NIM's 13.0 s) and the least reliable under
  burst load.

## What needs a real key / GPU (not verified here)

- **Live OpenAI / Claude / Meta calls**: `--provider
  openai|anthropic|meta` need that provider's key (`OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, or `LLAMA_API_KEY`). No key for those exists
  here and none was invented; those live paths are implemented but
  **untested live** — what the tests prove is that each client builds
  the correct request and parses its provider's response format
  (injected transport, no network). **Live NIM and live Cerebras are
  verified** (see the sections above). The Cerebras key used for the
  live run was transient and is not stored in this repo; set
  `CEREBRAS_API_KEY` or store it in the `custom.cerebras` vault
  connector to use `--provider cerebras` again. `meta` additionally
  needs a host that still serves Llama (NIM no longer does — see the
  Providers notes).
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
tests/           59 unit tests (unittest, stdlib)
workflow.yml     NAT config (validated: `nat validate` passes, see above)
pyproject.toml   packaging + NAT plugin entry point (`nat.components`)
```
