"""Groundedness / correctness evals for the agent.

Runs every case in ``cases.json`` against the agent and checks:
- expected facts are present in the answer (``contains``)
- forbidden strings are absent (``not_contains``) — catches
  hallucinated numbers and invented answers
- the expected tool was used (``tool``), when one is specified
- the expected docs are cited (``citations``), when any are specified

Default mode is mock (offline, deterministic, no key). ``--provider``
runs the same cases against a live provider (NIM by default; also
``openai``, ``anthropic``/``claude``, ``meta``/``llama``) — each needs
its own API key. ``--nim`` is shorthand for ``--provider nim``.

Exit code is 0 iff every case passes; a summary table is printed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nim_agent.agent import Agent  # noqa: E402
from nim_agent.llm import MockLLMClient, _PROVIDER_KEY_HINTS, make_client  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_cases(path: Path = HERE / "cases.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_case(agent: Agent, case: dict) -> dict:
    started = time.perf_counter()
    ans = agent.ask(case["question"])
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    text = ans.text.lower()
    failures: list[str] = []
    for expected in case.get("contains", []):
        if expected.lower() not in text:
            failures.append(f"missing expected text: {expected!r}")
    for forbidden in case.get("not_contains", []):
        if forbidden.lower() in text:
            failures.append(f"forbidden text present: {forbidden!r}")
    expected_tool = case.get("tool")
    if expected_tool:
        used = [c["tool"] for c in ans.tool_calls]
        if expected_tool not in used:
            failures.append(f"expected tool {expected_tool!r}, used {used}")
    for doc in case.get("citations", []):
        if doc not in ans.citations:
            failures.append(f"expected citation {doc!r}, got {ans.citations}")
    return {
        "id": case["id"],
        "question": case["question"],
        "passed": not failures,
        "failures": failures,
        "source": ans.source,
        "latency_ms": latency_ms,
        "answer": ans.text,
    }


def run_evals(agent: Agent, cases: list[dict]) -> dict:
    results = [run_case(agent, c) for c in cases]
    passed = sum(1 for r in results if r["passed"])
    latencies = sorted(r["latency_ms"] for r in results)
    n = len(latencies)
    p50 = latencies[n // 2] if n else 0.0
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "latency_ms_p50": p50,
        "mode": agent.mode,
        "results": results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the agent evals.")
    parser.add_argument("--provider", default=None,
                        choices=["nim", "openai", "anthropic", "claude", "meta", "llama"],
                        help="Live provider to evaluate (default: mock).")
    parser.add_argument("--nim", action="store_true",
                        help="Shorthand for --provider nim.")
    parser.add_argument("--cases", default=str(HERE / "cases.json"))
    parser.add_argument("--docs", default=str(HERE.parent / "docs"))
    args = parser.parse_args(argv)

    live = args.nim or args.provider is not None
    if live:
        provider = "nim" if args.nim else args.provider
        try:
            client = make_client(provider)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if client is None:
            canonical = {"claude": "anthropic", "llama": "meta"}.get(provider, provider)
            hint = _PROVIDER_KEY_HINTS.get(canonical, "")
            print(f"error: --provider {provider} needs {hint} set.",
                  file=sys.stderr)
            return 2
        agent = Agent(args.docs, llm=client, mode=client.provider)
    else:
        agent = Agent(args.docs, llm=MockLLMClient(), mode="mock")

    summary = run_evals(agent, load_cases(Path(args.cases)))
    for r in summary["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['id']:<16} {r['latency_ms']:>7.2f} ms  {r['question']}")
        for f in r["failures"]:
            print(f"         - {f}")
    print(f"\n{summary['passed']}/{summary['total']} passed "
          f"(mode={summary['mode']}, latency p50={summary['latency_ms_p50']} ms)")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
