"""V6/V7: provider-neutral agent loop.

* A tool registry maps tool names to real Python functions plus JSON schemas.
* OpenAI function calling (Chat Completions `tools`) drives multiple tool-calling rounds.
* If no OPENAI_API_KEY is configured (or the call fails), a deterministic rule-based planner picks
  and EXECUTES the same tools instead; the answer is labelled so.
* Every tool call is traced: round, tool name, arguments, status, duration.
"""
import json
import os
import time

import requests

MAX_ROUNDS = 6
MAX_HISTORY = 12
OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class AgentError(Exception):
    pass


class Tool:
    def __init__(self, name, description, parameters, fn):
        self.name, self.description, self.parameters, self.fn = name, description, parameters, fn

    def schema(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                   "parameters": self.parameters}}


def make_call(registry, trace):
    """Return call(name, args, round) that runs a tool safely and records a trace entry."""
    def call(name, args, rnd):
        t0 = time.perf_counter()
        status, result = "ok", None
        tool = registry.get(name)
        try:
            if tool is None:
                raise AgentError(f"unknown tool '{name}'")
            result = tool.fn(**(args or {}))
            if isinstance(result, dict) and result.get("error"):
                status = "error"
        except TypeError as exc:
            status, result = "error", {"error": f"bad arguments: {exc}"}
        except Exception as exc:  # tool failures are reported to the model, never crash the app
            status, result = "error", {"error": f"{type(exc).__name__}: {exc}"}
        ms = round((time.perf_counter() - t0) * 1000, 1)
        trace.append({"round": rnd, "tool": name, "args": json.dumps(args or {}, default=str),
                      "status": status, "ms": ms,
                      "result": json.dumps(result, default=str)[:300]})
        return result
    return call


def _openai_loop(registry, system, history, message, call, trace):
    key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    if not key or "your-" in key:
        raise AgentError("OPENAI_API_KEY is missing in .env")
    msgs = [{"role": "system", "content": system}] + history[-MAX_HISTORY:] + \
           [{"role": "user", "content": message}]
    tools = [t.schema() for t in registry.values()]
    for rnd in range(1, MAX_ROUNDS + 1):
        try:
            r = requests.post(OPENAI_URL, headers={"Authorization": f"Bearer {key}"},
                              json={"model": model, "messages": msgs, "tools": tools,
                                    "tool_choice": "auto", "temperature": 0.1}, timeout=60)
        except requests.RequestException:
            raise AgentError("could not reach the OpenAI API") from None
        if r.status_code != 200:
            raise AgentError(f"OpenAI returned HTTP {r.status_code}")
        try:
            msg = r.json()["choices"][0]["message"]
        except (KeyError, IndexError, ValueError):
            raise AgentError("unexpected OpenAI response") from None
        calls = msg.get("tool_calls")
        if not calls:
            return (msg.get("content") or "").strip(), f"OpenAI ({model}) function calling"
        msgs.append({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
        for tc in calls:  # one round can hold several tool calls
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except ValueError:
                args = {}
            result = call(tc["function"]["name"], args, rnd)
            msgs.append({"role": "tool", "tool_call_id": tc["id"],
                         "content": json.dumps(result, default=str)[:6000]})
    return ("I stopped after the maximum number of tool rounds. Partial results are in the trace.",
            f"OpenAI ({model}) function calling")


def run_agent(registry, system, history, message, planner, mode="auto"):
    """Return dict(answer, label, notice, trace, rounds). history = list of {role, content}."""
    trace = []
    call = make_call(registry, trace)
    notice = None
    if mode != "rules":
        try:
            answer, label = _openai_loop(registry, system, history, message, call, trace)
            return {"answer": answer, "label": label, "notice": None, "trace": trace,
                    "rounds": max([t["round"] for t in trace], default=0)}
        except AgentError as exc:
            trace.clear()  # discard partial LLM trace so the fallback trace is clean
            notice = f"OpenAI not used ({exc}). Rule-based planner used; the tools below were really executed."
    answer = planner(message, history, call)
    return {"answer": answer, "label": "Rule-based planner (no LLM), real tool execution",
            "notice": notice, "trace": trace, "rounds": max([t["round"] for t in trace], default=0)}
