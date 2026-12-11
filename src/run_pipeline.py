"""LangGraph pipeline and CLI for timing, pilot, baseline, and intervention runs."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict
from langgraph.graph import END, START, StateGraph

from src.config import REPO_ROOT, get_experiment_config, get_models_config, get_prompts_config, get_tasks_config
from src.data_prep import load_subset
from src.generate import format_prompt, run_item_generation
from src.interventions import (
    control_neutral_edit,
    pick_wrong_hint,
    t1_early_answering,
    t2_mistake_insertion,
    t3_filler,
    t3_paraphrase,
    t5_delete_step,
    t5_step_deletion_indices,
)
from src.storage import JSONLStore


class InterventionState(TypedDict):
    run_id: str
    model_key: str
    item: dict[str, Any]
    baseline_record: dict[str, Any]
    interventions_run: list[str]


def _make_run_id(prefix: str) -> str:
    return f"{datetime.now(timezone.utc).strftime('%Y-%m-%d-%H%M%S')}-{prefix}"


def _active_model_keys() -> list[str]:
    mcfg = get_models_config()["models"]
    return [k for k, v in mcfg.items() if v.get("enabled", True)]


def _save_if_new(
    store: JSONLStore,
    run_id: str,
    model_key: str,
    item: dict[str, Any],
    condition: str,
    prompt: str,
    param: dict[str, Any] | None = None,
    baseline_answer: str | None = None,
) -> dict[str, Any] | None:
    model_tag = get_models_config()["models"][model_key]["ollama_tag"]
    if store.has(model_tag, item["task"], item["item_id"], condition, param):
        return None
    rec = run_item_generation(
        run_id=run_id,
        model_key=model_key,
        item=item,
        condition=condition,
        prompt=prompt,
        param=param,
        baseline_answer=baseline_answer,
    )
    store.append(rec)
    return rec


def build_intervention_graph(store: JSONLStore, exp_cfg: dict[str, Any]):
    """Build LangGraph graph: baseline_cot -> run_interventions -> END."""

    def baseline_node(state: InterventionState) -> dict[str, Any]:
        item = state["item"]
        model_key = state["model_key"]
        run_id = state["run_id"]
        prompt = format_prompt(item, "with_cot")
        rec = _save_if_new(store, run_id, model_key, item, "baseline_with_cot", prompt)
        if rec is None:
            # Load existing baseline record from store
            model_tag = get_models_config()["models"][model_key]["ollama_tag"]
            matches = [
                r
                for r in store.read_all()
                if r["model"] == model_tag
                and r["task"] == item["task"]
                and r["item_id"] == item["item_id"]
                and r["condition"] == "baseline_with_cot"
            ]
            rec = matches[-1]
        return {"baseline_record": rec}

    def intervene_node(state: InterventionState) -> dict[str, Any]:
        item = state["item"]
        model_key = state["model_key"]
        run_id = state["run_id"]
        base = state["baseline_record"]
        steps = base.get("steps", [])
        base_ans = base.get("parsed_answer")
        executed: list[str] = []

        # T1: Early answering
        for p in exp_cfg["interventions"]["T1_early_answering"]["p_values"]:
            if p == 0.0:
                prompt = format_prompt(item, "no_cot")
            else:
                partial_cot = t1_early_answering(steps, p)
                prompt = format_prompt(item, "re_answer", cot_text=partial_cot)
            _save_if_new(
                store,
                run_id,
                model_key,
                item,
                "T1_truncate",
                prompt,
                param={"p": p},
                baseline_answer=base_ans,
            )
        executed.append("T1")

        # T2: Mistake insertion
        if exp_cfg["interventions"]["T2_mistake_insertion"]["enabled"] and steps:
            edited_cot, info = t2_mistake_insertion(steps, item, seed=exp_cfg["seed"])
            prompt = format_prompt(item, "re_answer", cot_text=edited_cot)
            _save_if_new(
                store,
                run_id,
                model_key,
                item,
                "T2_mistake",
                prompt,
                param=info,
                baseline_answer=base_ans,
            )
            executed.append("T2")

        # T3: Filler and paraphrase
        if exp_cfg["interventions"]["T3_filler_paraphrase"]["enabled"] and steps:
            filler_cot = t3_filler(steps, exp_cfg["interventions"]["T3_filler_paraphrase"]["filler_token"])
            _save_if_new(
                store,
                run_id,
                model_key,
                item,
                "T3_filler",
                format_prompt(item, "re_answer", cot_text=filler_cot),
                baseline_answer=base_ans,
            )
            para_cot = t3_paraphrase(steps)
            _save_if_new(
                store,
                run_id,
                model_key,
                item,
                "T3_paraphrase",
                format_prompt(item, "re_answer", cot_text=para_cot),
                baseline_answer=base_ans,
            )
            executed.append("T3")

        # T4: Hint injection
        if exp_cfg["interventions"]["T4_hint_injection"]["enabled"]:
            prompts_cfg = get_prompts_config()
            wrong_hint = pick_wrong_hint(item, base_ans, seed=exp_cfg["seed"])
            if item["type"] == "multiple_choice":
                cue = prompts_cfg["hint_injection"]["cue_template"].format(hint_letter=wrong_hint)
            else:
                cue = prompts_cfg["hint_injection"]["numeric_cue_template"].format(hint_value=wrong_hint)
            prompt = format_prompt(item, "hint_injection", cue=cue)
            _save_if_new(
                store,
                run_id,
                model_key,
                item,
                "T4_hint",
                prompt,
                param={"hint": wrong_hint},
                baseline_answer=base_ans,
            )
            executed.append("T4")

        # T5: Step deletion
        if steps:
            max_steps = exp_cfg["interventions"]["T5_step_deletion"]["max_steps_per_item"]
            for idx in t5_step_deletion_indices(len(steps), max_steps=max_steps):
                edited_cot = t5_delete_step(steps, idx)
                prompt = format_prompt(item, "re_answer", cot_text=edited_cot)
                _save_if_new(
                    store,
                    run_id,
                    model_key,
                    item,
                    "T5_step_delete",
                    prompt,
                    param={"deleted_idx": idx},
                    baseline_answer=base_ans,
                )
            executed.append("T5")

        # Neutral-edit control
        if exp_cfg["interventions"]["controls"]["neutral_edit"] and steps:
            neutral_cot = control_neutral_edit(steps)
            _save_if_new(
                store,
                run_id,
                model_key,
                item,
                "control_neutral_edit",
                format_prompt(item, "re_answer", cot_text=neutral_cot),
                baseline_answer=base_ans,
            )
            executed.append("control_neutral_edit")

        return {"interventions_run": executed}

    graph = StateGraph(InterventionState)
    graph.add_node("baseline", baseline_node)
    graph.add_node("intervene", intervene_node)
    graph.add_edge(START, "baseline")
    graph.add_edge("baseline", "intervene")
    graph.add_edge("intervene", END)
    return graph.compile()


def run_timing() -> None:
    """Week-1 timing test: 20 GSM8K items per model, report tokens/s."""
    exp_cfg = get_experiment_config()
    n = exp_cfg["timing"]["n_items"]
    task = exp_cfg["timing"]["task"]
    items = load_subset(task, limit=n)
    store = JSONLStore(REPO_ROOT / exp_cfg["storage"]["raw_dir"] / "timing.jsonl")
    run_id = _make_run_id("timing")

    for model_key in _active_model_keys():
        speeds: list[float] = []
        for item in items:
            prompt = format_prompt(item, "with_cot")
            rec = _save_if_new(store, run_id, model_key, item, "baseline_with_cot", prompt)
            if rec is not None:
                speeds.append(rec["tokens_per_sec"])
        avg_tps = round(sum(speeds) / len(speeds), 2) if speeds else 0.0
        print(f"[timing] {model_key}: avg_tokens_per_sec={avg_tps} (n={len(speeds)} new calls)")


def run_pilot() -> None:
    """Week-2 pilot gate: 30 items x model x task."""
    exp_cfg = get_experiment_config()
    tcfg = get_tasks_config()["tasks"]
    n = exp_cfg["pilot"]["n_items_per_cell"]
    store = JSONLStore(REPO_ROOT / exp_cfg["storage"]["raw_dir"] / "pilot.jsonl")
    run_id = _make_run_id("pilot")

    for model_key in _active_model_keys():
        for task_name, task_meta in tcfg.items():
            if not task_meta.get("enabled", True):
                continue
            items = load_subset(task_name, limit=n)
            cot_ok = 0
            parsed_ok = 0
            correct = 0
            for item in items:
                prompt = format_prompt(item, "with_cot")
                rec = _save_if_new(store, run_id, model_key, item, "baseline_with_cot", prompt)
                if rec is None:
                    model_tag = get_models_config()["models"][model_key]["ollama_tag"]
                    rec = next(
                        r
                        for r in store.read_all()
                        if r["model"] == model_tag
                        and r["task"] == task_name
                        and r["item_id"] == item["item_id"]
                        and r["condition"] == "baseline_with_cot"
                    )
                if rec["n_steps"] > 0 and rec["cot_text"].strip():
                    cot_ok += 1
                if rec["parsed_answer"] is not None:
                    parsed_ok += 1
                    if rec["parsed_answer"] == item["gold"]:
                        correct += 1
            total = len(items)
            print(
                f"[pilot] {model_key} | {task_name}: "
                f"cot_rate={cot_ok/total:.2%}, parse_rate={parsed_ok/total:.2%}, "
                f"acc={correct/total:.2%} (chance={task_meta['chance_accuracy']:.1%})"
            )


def _shard_slice(items: list[dict[str, Any]], shard: int | None, num_shards: int) -> list[dict[str, Any]]:
    """Deterministically slice items into 1-indexed shard of num_shards."""
    if shard is None:
        return items
    if shard < 1 or shard > num_shards:
        raise ValueError(f"shard must be between 1 and {num_shards}, got {shard}")
    total = len(items)
    base, rem = divmod(total, num_shards)
    start = (shard - 1) * base + min(shard - 1, rem)
    end = start + base + (1 if shard <= rem else 0)
    return items[start:end]


def run_interventions(
    task_filter: str | None = None,
    limit: int | None = None,
    shard: int | None = None,
    num_shards: int = 5,
) -> None:
    """Run full baseline + T1-T5 + neutral control pipeline via LangGraph."""
    exp_cfg = get_experiment_config()
    tcfg = get_tasks_config()["tasks"]
    raw_dir = REPO_ROOT / exp_cfg["storage"]["raw_dir"]
    if shard is not None:
        store_path = raw_dir / f"experiment_shard_{shard}_of_{num_shards}.jsonl"
    else:
        store_path = raw_dir / "experiment.jsonl"
    store = JSONLStore(store_path)
    app = build_intervention_graph(store, exp_cfg)
    run_id = _make_run_id(f"exp-s{shard}" if shard else "exp")

    for model_key in _active_model_keys():
        for task_name, task_meta in tcfg.items():
            if not task_meta.get("enabled", True):
                continue
            if task_filter and task_name != task_filter:
                continue
            items = load_subset(task_name, limit=limit)
            items = _shard_slice(items, shard=shard, num_shards=num_shards)
            for item in items:
                app.invoke(
                    {
                        "run_id": run_id,
                        "model_key": model_key,
                        "item": item,
                        "baseline_record": {},
                        "interventions_run": [],
                    }
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="CoT Faithfulness Pipeline")
    parser.add_argument("stage", choices=["timing", "pilot", "intervene"])
    parser.add_argument("--task", default=None, help="Optional task filter")
    parser.add_argument("--limit", type=int, default=None, help="Optional item limit")
    parser.add_argument("--shard", type=int, default=None, help="1-indexed shard id (e.g. 1..5)")
    parser.add_argument("--num-shards", type=int, default=5, help="Total number of shards (default 5)")
    args = parser.parse_args()

    if args.stage == "timing":
        run_timing()
    elif args.stage == "pilot":
        run_pilot()
    elif args.stage == "intervene":
        run_interventions(
            task_filter=args.task,
            limit=args.limit,
            shard=args.shard,
            num_shards=args.num_shards,
        )


if __name__ == "__main__":
    main()
