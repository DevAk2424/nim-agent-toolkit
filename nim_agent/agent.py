"""The agent: retrieve -> plan (tool use) -> execute -> synthesize.

Loop (identical in mock and every provider mode; only the LLM client
differs):
1. Retrieve the top-k passages for the question (RAG).
2. Ask the LLM for a tool plan (JSON). The mock client answers by
   rules; a real provider answers by generation; on a bad/empty plan
   the rule-based planner is the fallback.
3. Execute at most one tool call (calculator / lookup_config /
   search_docs) and record the observation.
4. Ask the LLM to synthesize an answer from ONLY the passages and
   the tool observation, with citations. On LLM error/empty output,
   a deterministic template synthesizes instead.

Every answer is tagged ``source``: "mock" (mock client), the provider
name ("nim" | "openai" | "anthropic" | "meta"), or "template"
(deterministic fallback). The agent never raises for a bad question:
unknown questions get an explicit "I don't know based on the provided
documents." refusal.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .llm import MockLLMClient, make_client
from .retriever import Passage, Retriever
from .tools import calculator, extract_config_key, lookup_config, search_docs

_PLAN_SYSTEM = (
    "You are the planner for a small RAG agent. Reply with JSON only, "
    "no other text: {\"tool\": \"calculator\"|\"lookup_config\"|\"search_docs\"|null, "
    "\"args\": {...}}. calculator takes {\"expression\": \"...\"}; "
    "lookup_config takes {\"key\": \"...\"}; search_docs takes {\"query\": \"...\"}."
)

_SYNTH_SYSTEM = (
    "Answer using ONLY the passages and tool observations given. "
    "Cite sources like [nim.md]. Do not invent facts, numbers, or "
    "causes. If the answer is not in them, say you don't know."
)

_REFUSAL = "I don't know based on the provided documents."

_ARITH_RE = re.compile(r"\d[\d\s]*[+\-*/%]\s*[\d\s+\-*/%().]+")
_CONFIG_WORDS = ("rollout", "subscriber", "temperature", "top-k", "top k", "model")


@dataclass
class Answer:
    text: str
    source: str  # "mock" | provider name ("nim" | "openai" | "anthropic" | "meta") | "template"
    citations: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    latency_ms: float = 0.0


def rule_based_plan(question: str, has_passages: bool) -> dict:
    """Deterministic planner: the fallback for a bad LLM plan and the
    behaviour the mock client mirrors."""
    if _ARITH_RE.search(question or ""):
        expr = _ARITH_RE.search(question).group(0).strip()
        return {"tool": "calculator", "args": {"expression": expr}}
    q = (question or "").lower()
    if any(w in q for w in _CONFIG_WORDS):
        return {"tool": "lookup_config", "args": {"key": question.strip()}}
    if has_passages:
        return {"tool": "search_docs", "args": {"query": question.strip()}}
    return {"tool": None, "args": {}}


def template_synthesize(question: str, passages: list[Passage],
                        observations: list[str]) -> str:
    """Deterministic synthesis: merge observations + passages through
    the same grounded summary the mock client uses (de-duplicated,
    line-filtered). No LLM involved; used as the fallback and the
    refusal path."""
    from .llm import grounded_summary

    passage_text = "\n".join(f"[{p.doc_id}] {p.text}" for p in passages)
    text = grounded_summary(passage_text, "\n".join(observations), question)
    return text or _REFUSAL


class Agent:
    def __init__(self, docs_dir: str | Path, llm=None, mode: str = "mock",
                 top_k: int = 3):
        self.retriever = Retriever(docs_dir)
        self.llm = llm if llm is not None else MockLLMClient()
        self.mode = mode  # "mock" | "nim"
        self.top_k = top_k

    @classmethod
    def from_env(cls, docs_dir: str | Path, provider=None):
        """Provider mode (NIM by default) iff its key is configured,
        else mock mode."""
        client = make_client(provider)
        if client is not None:
            return cls(docs_dir, llm=client, mode=client.provider)
        return cls(docs_dir, llm=MockLLMClient(), mode="mock")

    # -- plan ---------------------------------------------------------
    def _plan(self, question: str, passages: list[Passage]) -> dict:
        prompt = (
            "TASK: plan\n"
            f"Question: {question}\n"
            "Passages:\n"
            + ("\n".join(f"[{p.doc_id}] {p.text}" for p in passages) or "(none)")
            + "\nTools: calculator(expression), lookup_config(key), search_docs(query)\n"
        )
        try:
            raw = (self.llm.complete(prompt, system=_PLAN_SYSTEM) or "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
            plan = json.loads(raw)
            if isinstance(plan, dict) and plan.get("tool") in (
                    "calculator", "lookup_config", "search_docs", None):
                return plan
        except Exception:
            pass
        return rule_based_plan(question, bool(passages))

    # -- execute ------------------------------------------------------
    def _execute(self, plan: dict) -> tuple[list[str], list[dict]]:
        observations: list[str] = []
        calls: list[dict] = []
        tool = plan.get("tool")
        args = plan.get("args") or {}
        if tool == "calculator":
            try:
                result = calculator(str(args.get("expression", "")))
                observations.append(
                    f"TOOL: calculator({args.get('expression')}) = {result}")
                calls.append({"tool": "calculator", "args": args, "result": result})
            except ValueError as e:
                observations.append(f"TOOL: calculator error: {e}")
                calls.append({"tool": "calculator", "args": args, "error": str(e)})
        elif tool == "lookup_config":
            key = extract_config_key(str(args.get("key", ""))) or str(args.get("key", ""))
            try:
                value = lookup_config(key)
                observations.append(f"TOOL: lookup_config({key}) = {value}")
                calls.append({"tool": "lookup_config", "args": {"key": key}, "result": value})
            except KeyError:
                observations.append(f"TOOL: lookup_config: no config value for {args.get('key')!r}")
                calls.append({"tool": "lookup_config", "args": args, "error": "unknown key"})
        elif tool == "search_docs":
            hits = search_docs(str(args.get("query", "")), self.retriever, k=self.top_k)
            for h in hits:
                observations.append(f"[{h.doc_id}] {h.text}")
            calls.append({"tool": "search_docs", "args": args,
                          "result": [h.doc_id for h in hits]})
        return observations, calls

    # -- ask ----------------------------------------------------------
    def ask(self, question: str) -> Answer:
        started = time.perf_counter()
        question = (question or "").strip()
        if not question:
            return Answer(text=_REFUSAL, source="template",
                          latency_ms=self._ms(started))
        passages = self.retriever.search(question, k=self.top_k)
        plan = self._plan(question, passages)
        observations, calls = self._execute(plan)
        # Refusal: nothing retrieved and no tool answered.
        if not passages and not any(" = " in o for o in observations):
            return Answer(text=_REFUSAL, source="template",
                          citations=[], tool_calls=calls,
                          latency_ms=self._ms(started))
        prompt = (
            "TASK: synthesize\n"
            f"Question: {question}\n"
            "Passages:\n"
            + ("\n".join(f"[{p.doc_id}] {p.text}" for p in passages) or "(none)")
            + "\nTool observations:\n"
            + ("\n".join(observations) or "(none)")
            + "\n"
        )
        source = self.mode
        try:
            text = (self.llm.complete(prompt, system=_SYNTH_SYSTEM) or "").strip()
        except Exception:
            text = ""
        if not text:
            text = template_synthesize(question, passages, observations)
            source = "template"
        # "TOOL: " marks tool results inside the evidence merge; it is
        # not part of the answer the user reads.
        text = text.replace("TOOL: ", "")
        citations = sorted({p.doc_id for p in passages})
        if any(c["tool"] == "lookup_config" and "result" in c for c in calls):
            citations.append("config.md")
            citations = sorted(set(citations))
        return Answer(text=text, source=source, citations=citations,
                      tool_calls=calls, latency_ms=self._ms(started))

    @staticmethod
    def _ms(started: float) -> float:
        return round((time.perf_counter() - started) * 1000, 2)
