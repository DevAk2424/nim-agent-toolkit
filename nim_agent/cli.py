"""CLI: python -m nim_agent ask "question" [--nim] [--trace]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agent import Agent
from .llm import MockLLMClient, NIMClient

DEFAULT_DOCS = Path(__file__).resolve().parent.parent / "docs"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="nim-agent",
                                     description="Small RAG agent on NVIDIA NIM / mock.")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="Ask the agent a question.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument("--nim", action="store_true",
                     help="Use the live NIM endpoint (needs NVIDIA_API_KEY).")
    ask.add_argument("--trace", action="store_true",
                     help="Print tool calls, citations, source and latency.")
    ask.add_argument("--docs", default=str(DEFAULT_DOCS),
                     help="Path to the docs corpus (default: ./docs).")
    args = parser.parse_args(argv)

    if args.command == "ask":
        if args.nim:
            client = NIMClient.from_env()
            if client is None:
                print("error: --nim needs NVIDIA_API_KEY (or NGC_API_KEY) set.",
                      file=sys.stderr)
                return 2
            agent = Agent(args.docs, llm=client, mode="nim")
        else:
            agent = Agent(args.docs, llm=MockLLMClient(), mode="mock")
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
