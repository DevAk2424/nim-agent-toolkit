# NIM Agent Toolkit — a small RAG agent on NVIDIA NIM + NeMo Agent Toolkit

A small Python agent that answers questions over a local document set
using RAG, with real tool use (calculator, document search, config
lookup) and a groundedness eval harness. Built on NVIDIA NIM
(`meta/llama-3.1-8b-instruct` via `https://integrate.api.nvidia.com/v1`)
and the NeMo Agent Toolkit (`nvidia-nat`, CLI `nat`).

## Architecture

```
question
  │
  ▼
Retriever (TF-IDF / cosine, stdlib, docs/*.md)
  │  top-3 passages
  ▼
Planner ──► tool call (at most one per question)
  │         calculator | search_docs | lookup_config
  │         (LLM-chosen in NIM mode, rule-based in mock mode,
  │          rule-based fallback if the LLM plan is unparseable)
  ▼
Synthesizer (LLM in NIM mode, deterministic template in mock mode)
  │
  ▼
Answer { text, source: mock | nim | template, citations, tool_calls, latency_ms }
```

Every answer carries its `source` so mock/template output can never
pass as LLM output, and citations are computed by the agent from the
retrieval + tool results — not taken from LLM text. Unknown questions
get an explicit refusal ("I don't know based on the provided
documents.") instead of a hallucinated answer.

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
  Status: **not validated** — `nat validate` accepts the `llms` (nim)
  section but cannot resolve the custom function types until this
  package is installed as a NAT plugin, and the core package ships no
  ReAct agent workflow provider (that comes with a framework plugin
  such as `nvidia-nat[langchain]`). The file says so at the top.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # nvidia-nat>=1.9

# Mock mode (default): offline, deterministic, no key, no GPU
python -m nim_agent ask "What is the NIM endpoint URL?" --trace
python -m nim_agent ask "What is 17 * 24 + 3?"

# Live NIM mode: needs an NVIDIA API key
export NVIDIA_API_KEY=<your key>   # or NGC_API_KEY
python -m nim_agent ask "What is the NIM endpoint URL?" --nim --trace

# Evals (mock by default; --nim for live)
python evals/run_evals.py
python evals/run_evals.py --nim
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
| Unit tests pass | **39 tests, 0 failures** — `python -m unittest discover -s tests` (0.026 s). Covers retriever, tools, both LLM clients, agent loop (mock), NAT registration, eval harness. |
| Evals pass in mock mode | **8/8 cases** — `python evals/run_evals.py` (latency p50 0.29 ms). Cases: NIM endpoint, NIM model, calculator (411), config rollout (50%), flag-propagation p50 (20.5 ms), SSE fan-out (50 subs, 0 misses), refusal on an unknown question, NAT install command. Each case checks expected facts present, forbidden strings absent, expected tool used, expected citations. |
| `nvidia-nat` 1.9.0 installs & imports | `pip install nvidia-nat` succeeded in the sandbox venv; `nat --help` and `nat.builder` / `nat.data_models` import cleanly. |
| Tools registered with NAT | `GlobalTypeRegistry.get().get_function(...)` resolves all three config types (test in `tests/test_nat_tools.py`). |
| NIM config builds from env | `nim_llm_config_from_env()` returns a `NIMModelConfig` (type `nim`, model `meta/llama-3.1-8b-instruct`, base `https://integrate.api.nvidia.com/v1`) with a key, `None` without one. The HTTP client is exercised with an injected transport in tests (no network). |
| `workflow.yml` `llms` section | Accepted by `nat validate`. The `functions` section is not (see above). |

## What needs a real key / GPU (not verified here)

- **Live NIM calls**: `python -m nim_agent ask ... --nim` and
  `python evals/run_evals.py --nim` need `NVIDIA_API_KEY` (or
  `NGC_API_KEY`). No key exists in this sandbox and none was invented;
  the live path is implemented (same stdlib OpenAI-compatible client
  pattern as the feature-flag project's explainer) but **untested
  live**.
- **`nat run --config_file workflow.yml`**: needs the package
  installed as a NAT plugin plus a ReAct agent provider plugin.
- No GPU is needed anywhere in this project: the toolkit runs
  CPU-only, the mock runs offline, and NIM is a hosted API.

## Layout

```
nim_agent/
  agent.py       retrieve -> plan -> tool -> synthesize; Answer w/ source + citations
  llm.py         NIMClient (OpenAI-compatible, stdlib) + MockLLMClient (deterministic)
  retriever.py   TF-IDF/cosine over docs/ (stdlib)
  tools.py       calculator, search_docs, lookup_config (plain Python)
  nat_tools.py   the same tools as real NAT @register_function functions + NIMModelConfig
  cli.py         python -m nim_agent ask "..." [--nim] [--trace]
docs/            6 short docs (NIM, NAT, feature flags, SSE, evals, config)
evals/           cases.json (8 cases) + run_evals.py
tests/           39 unit tests (unittest, stdlib)
workflow.yml     NAT config (see status note at its top)
```
