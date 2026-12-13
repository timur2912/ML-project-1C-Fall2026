"""Agent loop on LangGraph: generate -> (tool calls?) -> execute tools -> generate -> ... -> END.

The prompt is built with the model's own chat template (Qwen2.5 tool-calling format), so the model sees
exactly what it was trained on; no framework system prompts are injected.
"""
from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from litetuning.tools import TOOLS, execute

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class AgentState(TypedDict):
    tools: list[dict]              # tool schemas given to the chat template
    messages: list[dict]
    pending_calls: list[dict]      # parsed calls from the last assistant turn
    calls_log: list[dict]          # every call attempted: {name, arguments, ok, result, raw}
    turns: int
    gen_tokens: int
    raw_outputs: list[str]
    parse_errors: int


def parse_tool_calls(text: str) -> tuple[list[dict], int]:
    """Extract Qwen-style <tool_call>{json}</tool_call> blocks. Returns (calls, n_unparseable)."""
    calls, bad = [], 0
    for m in TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
            else:
                bad += 1
        except json.JSONDecodeError:
            bad += 1
    # a dangling <tool_call> without closing tag also counts as a parse failure
    if text.count("<tool_call>") > len(calls) + bad:
        bad += text.count("<tool_call>") - len(calls) - bad
    return calls, bad


def strip_tool_calls(text: str) -> str:
    return TOOL_CALL_RE.sub("", text).replace("<tool_call>", "").strip()


def build_graph(model, tokenizer, max_turns: int = 4, max_tokens: int = 512):
    from mlx_lm import generate as mlx_generate

    def generate_node(state: AgentState) -> dict:
        prompt = tokenizer.apply_chat_template(
            state["messages"], tools=state["tools"], add_generation_prompt=True, tokenize=False
        )
        text = mlx_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
        n_tok = len(tokenizer.encode(text))
        calls, bad = parse_tool_calls(text)
        msg: dict[str, Any] = {"role": "assistant", "content": strip_tool_calls(text)}
        if calls:
            msg["tool_calls"] = [{"type": "function", "function": c} for c in calls]
        return {
            "messages": state["messages"] + [msg],
            "pending_calls": calls,
            "turns": state["turns"] + 1,
            "gen_tokens": state["gen_tokens"] + n_tok,
            "raw_outputs": state["raw_outputs"] + [text],
            "parse_errors": state["parse_errors"] + bad,
        }

    def execute_node(state: AgentState) -> dict:
        new_msgs, log = [], []
        for c in state["pending_calls"]:
            result, ok = execute(c["name"], c["arguments"])
            new_msgs.append({"role": "tool", "name": c["name"], "content": result})
            log.append({"name": c["name"], "arguments": c["arguments"], "ok": ok, "result": result})
        return {"messages": state["messages"] + new_msgs, "calls_log": state["calls_log"] + log,
                "pending_calls": []}

    def route(state: AgentState) -> str:
        if state["pending_calls"] and state["turns"] < max_turns:
            return "execute"
        return END

    g = StateGraph(AgentState)
    g.add_node("generate", generate_node)
    g.add_node("execute", execute_node)
    g.set_entry_point("generate")
    g.add_conditional_edges("generate", route, {"execute": "execute", END: END})
    g.add_edge("execute", "generate")
    return g.compile()


def run_episode(graph, system: str, user: str, tools: list[dict] = TOOLS) -> dict:
    init: AgentState = {
        "tools": tools,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "pending_calls": [], "calls_log": [], "turns": 0, "gen_tokens": 0,
        "raw_outputs": [], "parse_errors": 0,
    }
    final = graph.invoke(init, config={"recursion_limit": 50})
    last = final["messages"][-1]
    finished = last["role"] == "assistant" and not last.get("tool_calls")
    return {
        "messages": final["messages"],
        "calls": final["calls_log"],
        "turns": final["turns"],
        "gen_tokens": final["gen_tokens"],
        "parse_errors": final["parse_errors"],
        "finished": finished,
        "final_answer": last["content"] if finished else "",
        "raw_outputs": final["raw_outputs"],
    }
