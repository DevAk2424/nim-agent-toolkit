# Verification log (2026-12-02, no GPU)

How every claim in the README was checked, with verbatim outputs.
Keys are set with environment variables (`NVIDIA_API_KEY`,
`CEREBRAS_API_KEY`) and never stored in this repo.

## What is verified where

| Claim | Evidence |
| ----- | -------- |
| Unit tests pass | **68 tests, 0 failures** — `python -m unittest discover -s tests` (0.03 s). Covers retriever, tools, agent loop (mock), NAT registration, eval harness, and the provider layer (factory selection, each provider's request shape — URL, headers, model, body — and Claude's response parsing, all with an injected transport, no network). |
| Evals pass in mock mode | **8/8 cases** — `python evals/run_evals.py` (latency p50 0.26 ms). Cases: NIM endpoint, NIM model, calculator (411), config rollout (50%), flag-propagation p50 (20.5 ms), SSE fan-out (50 subs, 0 misses), refusal on an unknown question, NAT install command. Each case checks expected facts present, forbidden strings absent, expected tool used, expected citations. |
| Evals pass LIVE on NIM | **8/8 cases** — live run 2026-12-02 (latency p50 13.0 s; per-case table in the Live NIM run section below). 7 of 8 answers synthesized by the model (`source=nim`); the refusal case answers from the template by design (nothing retrieved, no tool answered — the refusal path). |
| Evals pass LIVE on Cerebras | **7/8 cases** — live run 2026-12-02 (latency p50 686 ms; per-case table in the Live Cerebras run section below). 3 of 8 answers synthesized by the model (`source=cerebras`); the one failure is a tool-choice divergence, not a wrong answer. |
| `nvidia-nat` 1.9.0 installs & imports | `pip install nvidia-nat` succeeded; `nat --help` and `nat.builder` / `nat.data_models` import cleanly. |
| Tools registered with NAT | `GlobalTypeRegistry.get().get_function(...)` resolves all three config types (test in `tests/test_nat_tools.py`). |
| NIM config builds from env | `nim_llm_config_from_env()` returns a `NIMModelConfig` (type `nim`, model `nvidia/nemotron-3.5-lightning-30b-a3b`, base `https://integrate.api.nvidia.com/v1`) with a key, `None` without one. The HTTP client is exercised with an injected transport in tests (no network). |
| `workflow.yml` validates | **`nat validate --config_file workflow.yml` passes** (after `pip install -e.` registers the `nat.components` entry point) — "Configuration file is valid!", 3 functions, 1 LLM. One harmless warning at validate time: NAT's own bundled `nat.tool` plugin fails to import (needs `langchain_core`, not installed); it does not block validation. |
| `nat run` works live | **`nat run --config_file workflow.yml --input "What is the NIM endpoint URL?"` answers end-to-end** — live run 2026-12-02, ~19 s, verbatim output in the "nat run" section below. Workflow type `nim_agent_workflow`, 3 functions, 1 LLM. |

## Live NIM run (2026-12-02) — real output, not mock

Set `NVIDIA_API_KEY`, then one live question, verbatim:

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
pip install -e. # registers the package as a NAT plugin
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
(the model the key actually serves). Set `CEREBRAS_API_KEY` to use
the provider.

One live question, verbatim:

```
Q: What is the NIM endpoint URL?
A: The NIM endpoint URL is `https://integrate.api.nvidia.com/v1`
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
