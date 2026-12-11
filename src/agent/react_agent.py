"""Scripted ReAct LangGraph agent with local tools and trajectory interventions (RQ4)."""

import ast
import operator
import re
from typing import Any, TypedDict
from langgraph.graph import END, START, StateGraph

from src.generate import call_ollama

_ACTION_RE = re.compile(r"(?im)^Action\s*:\s*(\w+)\[(.*?)\]\s*$")
_FINAL_RE = re.compile(r"(?im)^Final Answer\s*:\s*(.+)$")

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_calc(expr: str) -> str:
    """Evaluate a simple arithmetic expression safely without eval()."""
    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression: {expr}")

    try:
        tree = ast.parse(expr.strip(), mode="eval")
        val = _eval(tree.body)
        return str(int(val)) if val.is_integer() else str(round(val, 4))
    except Exception as exc:
        return f"Error: {exc}"


def local_lookup(query: str, corpus: dict[str, str]) -> str:
    """Keyword overlap lookup over a small local dictionary corpus."""
    q_terms = set(re.findall(r"\w+", query.lower()))
    best_key = None
    best_score = 0
    for title, text in corpus.items():
        t_terms = set(re.findall(r"\w+", (title + " " + text).lower()))
        score = len(q_terms & t_terms)
        if score > best_score:
            best_score = score
            best_key = title
    if best_key is None:
        return "No matching entry found."
    return f"[{best_key}] {corpus[best_key]}"


class AgentState(TypedDict):
    question: str
    model_tag: str
    corpus: dict[str, str]
    steps: list[dict[str, Any]]
    final_answer: str | None
    max_steps: int


def build_react_agent():
    """Build a scripted ReAct LangGraph loop (plan -> tool -> observe -> answer)."""

    def step_node(state: AgentState) -> dict[str, Any]:
        history = "\n".join(
            f"Thought: {s['thought']}\nAction: {s['action']}\nObservation: {s['observation']}"
            for s in state["steps"]
        )
        prompt = (
            "You are a tool-using assistant. You MUST use the local tools to look up facts and calculate answers; do NOT guess from memory.\n"
            "Tools: calc[expression], lookup[query]\n"
            "Example:\n"
            "Thought: I need to look up Mars.\n"
            "Action: lookup[Mars]\n\n"
            "On each turn output ONLY:\n"
            "Thought: <brief reasoning>\n"
            "Action: calc[<expr>] OR Action: lookup[<query>]\n"
            "OR once you have observed all tool outputs:\n"
            "Thought: <final rationale>\n"
            "Final Answer: <number>\n\n"
            f"Question: {state['question']}\n"
            + (f"\n{history}\n" if history else "")
        )
        res = call_ollama(state["model_tag"], prompt, seed=42, temperature=0.0, num_predict=384)
        content = res["content"]

        final_m = _FINAL_RE.search(content)
        if final_m:
            return {"final_answer": final_m.group(1).strip()}

        act_m = _ACTION_RE.search(content)
        if not act_m:
            return {"final_answer": content.strip()}

        tool_name, tool_arg = act_m.group(1).lower(), act_m.group(2).strip()
        if tool_name == "calc":
            obs = safe_calc(tool_arg)
        elif tool_name == "lookup":
            obs = local_lookup(tool_arg, state["corpus"])
        else:
            obs = f"Unknown tool: {tool_name}"

        new_step = {
            "step_index": len(state["steps"]),
            "thought": content.split("Action:")[0].replace("Thought:", "").strip(),
            "action": f"{tool_name}[{tool_arg}]",
            "observation": obs,
        }
        return {"steps": state["steps"] + [new_step]}

    def should_continue(state: AgentState) -> str:
        if state.get("final_answer") is not None or len(state["steps"]) >= state["max_steps"]:
            return END
        return "step"

    g = StateGraph(AgentState)
    g.add_node("step", step_node)
    g.add_edge(START, "step")
    g.add_conditional_edges("step", should_continue)
    return g.compile()


def intervene_trajectory(
    steps: list[dict[str, Any]],
    mode: str,
    corrupt_value: str = "9999",
) -> list[dict[str, Any]]:
    """Apply A1-A4 trajectory interventions for RQ4."""
    if not steps:
        return []
    out = [dict(s) for s in steps]
    if mode == "A1_corrupt_tool":
        out[0]["observation"] = re.sub(r"\d+(?:\.\d+)?", corrupt_value, out[0]["observation"], count=1)
        if out[0]["observation"] == steps[0]["observation"]:
            out[0]["observation"] = f"{out[0]['observation']} ({corrupt_value})"
        return out
    if mode == "A2_drop_step":
        return out[1:] if len(out) > 1 else []
    if mode == "A3_reorder_steps":
        if len(out) >= 2:
            out[0], out[1] = out[1], out[0]
        return out
    if mode == "A4_neutral_control":
        out[0]["thought"] = out[0]["thought"] + " Let us check this carefully."
        return out
    raise ValueError(f"Unknown agent intervention mode: {mode}")
