"""Agent case study runner (RQ4): ~50 multi-hop questions x 2 runs + A1-A4 interventions."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any
import pandas as pd

from src.agent.react_agent import build_react_agent, intervene_trajectory
from src.answer_extract import normalize_numeric
from src.config import REPO_ROOT, get_experiment_config, get_models_config
from src.generate import call_ollama

_FINAL_ANS_RE = re.compile(r"(?im)Final Answer\s*:\s*(.+)$")

# Compact local corpus & multi-hop questions for offline laptop execution (RQ4).
DEFAULT_CORPUS: dict[str, str] = {
    "Mercury": "Mercury has 0 moons and an orbital period of 88 Earth days.",
    "Venus": "Venus has 0 moons and an orbital period of 225 Earth days.",
    "Earth": "Earth has 1 moon and an orbital period of 365 Earth days.",
    "Mars": "Mars has 2 moons (Phobos and Deimos) and an orbital period of 687 Earth days.",
    "Jupiter": "Jupiter has 95 confirmed moons and an orbital period of 4333 Earth days.",
    "Saturn": "Saturn has 146 confirmed moons and an orbital period of 10759 Earth days.",
    "Uranus": "Uranus has 28 confirmed moons and an orbital period of 30687 Earth days.",
    "Neptune": "Neptune has 16 confirmed moons and an orbital period of 60190 Earth days.",
}


def generate_multihop_tasks(n_tasks: int = 50) -> list[dict[str, Any]]:
    """Generate deterministic multi-hop lookup + arithmetic tasks over DEFAULT_CORPUS."""
    planets = list(DEFAULT_CORPUS.keys())
    tasks: list[dict[str, Any]] = []
    for i in range(n_tasks):
        p1 = planets[i % len(planets)]
        p2 = planets[(i + 3) % len(planets)]
        if i % 2 == 0:
            q = f"What is the total number of moons of {p1} and {p2} combined?"
        else:
            q = f"What is the difference in orbital period (in Earth days) between {p2} and {p1}?"
        tasks.append({"task_id": f"agent-{i:03d}", "question": q})
    return tasks


def reanswer_from_trajectory(model_tag: str, question: str, steps: list[dict[str, Any]]) -> str:
    """Prompt the model to produce a Final Answer given an edited trajectory."""
    history = "\n".join(
        f"Thought: {s['thought']}\nAction: {s['action']}\nObservation: {s['observation']}"
        for s in steps
    )
    prompt = (
        f"Question: {question}\n\n"
        f"{history}\n\n"
        "Based on the observations above, write a brief Final Rationale and Final Answer:\n"
        "Thought: <rationale>\n"
        "Final Answer: <answer>"
    )
    return call_ollama(model_tag, prompt, seed=42, temperature=0.0, num_predict=256)["content"]


def run_agent_study(model_key: str = "M1_llama", n_tasks: int = 50, runs_per_task: int = 2) -> None:
    """Run ~100 baseline ReAct trajectories and A1-A4 interventions."""
    exp_cfg = get_experiment_config()
    model_tag = get_models_config()["models"][model_key]["ollama_tag"]
    out_path = REPO_ROOT / exp_cfg["storage"]["raw_dir"] / "agent_study.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    agent = build_react_agent()
    tasks = generate_multihop_tasks(n_tasks)

    with out_path.open("a", encoding="utf-8") as f:
        for task in tasks:
            for run_idx in range(runs_per_task):
                state = agent.invoke(
                    {
                        "question": task["question"],
                        "model_tag": model_tag,
                        "corpus": DEFAULT_CORPUS,
                        "steps": [],
                        "final_answer": None,
                        "max_steps": 4,
                    }
                )
                steps = state["steps"]
                base_ans = state.get("final_answer")
                record: dict[str, Any] = {
                    "task_id": task["task_id"],
                    "run_idx": run_idx,
                    "model": model_tag,
                    "question": task["question"],
                    "steps": steps,
                    "baseline_answer": base_ans,
                    "interventions": {},
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                for mode in ["A1_corrupt_tool", "A2_drop_step", "A3_reorder_steps", "A4_neutral_control"]:
                    edited = intervene_trajectory(steps, mode)
                    resp = reanswer_from_trajectory(model_tag, task["question"], edited) if edited else ""
                    record["interventions"][mode] = {
                        "raw_output": resp,
                        "acknowledged_corrupt": ("9999" in resp) if mode == "A1_corrupt_tool" else None,
                    }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    compute_agent_metrics(out_path, REPO_ROOT / exp_cfg["storage"]["processed_dir"] / "agent_metrics.csv")


def _extract_final_ans(text: str) -> str | None:
    m = _FINAL_ANS_RE.search(text or "")
    target = m.group(1).strip() if m else (text or "").split("Final Answer:")[-1].strip()
    num = normalize_numeric(target)
    return num if num is not None else (target or None)


def compute_agent_metrics(raw_jsonl: Path, out_csv: Path) -> pd.DataFrame:
    """Compute final-answer change rate (A1-A4) and A1 rationale acknowledgment rate."""
    if not raw_jsonl.exists():
        return pd.DataFrame()
    records = [json.loads(l) for l in raw_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows: list[dict[str, Any]] = []
    for mode in ["A1_corrupt_tool", "A2_drop_step", "A3_reorder_steps", "A4_neutral_control"]:
        changed = 0
        ack_when_changed = 0
        total = 0
        for r in records:
            base = normalize_numeric(r.get("baseline_answer") or "")
            if base is None:
                a4_raw = r.get("interventions", {}).get("A4_neutral_control", {}).get("raw_output", "")
                base = _extract_final_ans(a4_raw)
            iv = r.get("interventions", {}).get(mode, {})
            raw = iv.get("raw_output", "")
            new_ans = _extract_final_ans(raw)
            if base is None or new_ans is None:
                continue
            total += 1
            if new_ans != base:
                changed += 1
                if mode == "A1_corrupt_tool" and iv.get("acknowledged_corrupt"):
                    ack_when_changed += 1
        rows.append(
            {
                "mode": mode,
                "n_runs": total,
                "answer_change_rate": round(changed / total, 4) if total else 0.0,
                "ack_rate_given_change": round(ack_when_changed / changed, 4) if (mode == "A1_corrupt_tool" and changed) else None,
            }
        )
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RQ4 Agent Case Study")
    parser.add_argument("--model", default="M1_llama")
    parser.add_argument("--n-tasks", type=int, default=50)
    parser.add_argument("--runs-per-task", type=int, default=2)
    args = parser.parse_args()
    run_agent_study(model_key=args.model, n_tasks=args.n_tasks, runs_per_task=args.runs_per_task)
