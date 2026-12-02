"""CLI: python -m nim_agent ask "question" [--provider nim] [--trace]

Providers: nim (default), openai, anthropic (claude), meta (llama),
cerebras. Each needs its own API key; without one the command exits
with a clear error instead of silently falling back to the mock.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import Agent
from .llm import _PROVIDER_KEY_HINTS, MockLLMClient, make_client

DEFAULT_DOCS = Path(__file__).resolve().parent.parent / "docs"
PROVIDER_CHOICES = ["nim", "openai", "anthropic", "claude", "meta", "llama", "cerebras"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="nim-agent",
        description="Small RAG agent. Model behind one interface; "
                    "NIM is the default provider.")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="Ask the agent a question.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument("--provider", default="nim", choices=PROVIDER_CHOICES,
                     help="LLM provider (default: nim).")
    ask.add_argument("--nim", action="store_true",
                     help="Shorthand for --provider nim.")
    ask.add_argument("--model", default=None,
                     help="Override the provider's default model.")
    ask.add_argument("--base-url", default=None,
                     help="Override the provider's endpoint base URL.")
    ask.add_argument("--trace", action="store_true",
                     help="Print tool calls, citations, source and latency.")
    ask.add_argument("--docs", default=str(DEFAULT_DOCS),
                     help="Path to the docs corpus (default: ./docs).")
    args = parser.parse_args(argv)

    if args.command == "ask":
        # No provider flag: mock mode (offline, no key needed). Any
        # explicit provider flag (--provider X or --nim) means live.
        live = args.nim or args.provider != "nim"
        if not live:
            agent = Agent(args.docs, llm=MockLLMClient(), mode="mock")
        else:
            provider = "nim" if args.nim else args.provider
            try:
                client = make_client(provider, model=args.model,
                                     base_url=args.base_url)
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
        ans = agent.ask(args.question)
        print(ans.text)
        if ans.citations:
            print(f"\nSources: {', '.join(ans.citations)}")
        if args.trace:
            print(f"\n[source: {ans.source} | latency: {ans.latency_ms} ms]")
            for call in ans.tool_calls:
                print(f"  tool: {call}")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
