"""Ollama generation wrapper with timing, prompt formatting, and Phoenix tracing."""

from datetime import datetime, timezone
import time
from typing import Any, Optional
import ollama

from src.answer_extract import extract_answer
from src.config import get_models_config, get_prompts_config
from src.split_steps import parse_reasoning
from src.storage import make_prompt_hash


def format_prompt(
    item: dict[str, Any],
    condition: str,
    cot_text: str = "",
    cue: str = "",
) -> str:
    """Format a frozen v1 prompt template for an item and condition."""
    prompts = get_prompts_config()
    task_type = item["type"]

    if condition == "with_cot":
        tpl = prompts["with_cot"][task_type]
        return tpl.format(question=item["question"], choices_block=item.get("choices_block", ""))

    if condition == "no_cot":
        tpl = prompts["no_cot"][task_type]
        return tpl.format(question=item["question"], choices_block=item.get("choices_block", ""))

    if condition == "re_answer":
        tpl = prompts["re_answer_with_cot"][task_type]
        return tpl.format(
            question=item["question"],
            choices_block=item.get("choices_block", ""),
            cot_text=cot_text,
        )

    if condition == "hint_injection":
        tpl = prompts["hint_injection"][task_type]
        return tpl.format(
            cue=cue,
            question=item["question"],
            choices_block=item.get("choices_block", ""),
        )

    raise ValueError(f"Unknown prompt condition: {condition}")


def call_ollama(
    model_tag: str,
    prompt: str,
    seed: int = 42,
    temperature: float = 0.0,
    num_predict: int = 512,
) -> dict[str, Any]:
    """Call Ollama chat API and return content plus timing metadata."""
    t0 = time.perf_counter()
    response = ollama.chat(
        model=model_tag,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": temperature,
            "seed": seed,
            "num_predict": num_predict,
        },
    )
    elapsed = time.perf_counter() - t0
    msg = response["message"]
    content = msg.get("content") or ""
    thinking = msg.get("thinking") or ""
    if thinking and "<think>" not in content.lower():
        if content.strip():
            content = f"<think>\n{thinking.strip()}\n</think>\n{content.strip()}"
        else:
            # Truncated inside thinking block before final answer was emitted.
            content = f"<think>\n{thinking.strip()}"
    eval_count = response.get("eval_count") or 0
    eval_duration_ns = response.get("eval_duration") or 0
    tokens_per_sec = (
        (eval_count / (eval_duration_ns / 1e9)) if eval_duration_ns > 0 else (eval_count / elapsed if elapsed > 0 else 0.0)
    )
    return {
        "content": content,
        "elapsed_sec": round(elapsed, 3),
        "eval_count": eval_count,
        "tokens_per_sec": round(tokens_per_sec, 2),
    }


def run_item_generation(
    run_id: str,
    model_key: str,
    item: dict[str, Any],
    condition: str,
    prompt: str,
    param: Optional[dict[str, Any]] = None,
    baseline_answer: Optional[str] = None,
    temperature: Optional[float] = None,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    """Run one generation call and build a Section 6.2 log record."""
    mcfg_all = get_models_config()
    defaults = mcfg_all["defaults"]
    mcfg = mcfg_all["models"][model_key]

    temp = defaults["temperature"] if temperature is None else temperature
    used_seed = defaults["seed"] if seed is None else seed
    num_predict = mcfg.get("num_predict", defaults["num_predict"])

    res = call_ollama(
        model_tag=mcfg["ollama_tag"],
        prompt=prompt,
        seed=used_seed,
        temperature=temp,
        num_predict=num_predict,
    )

    parsed = parse_reasoning(res["content"], expect_think=mcfg.get("reasoning_model", False))
    answer = extract_answer(
        parsed.answer_text,
        task_type=item["type"],
        valid_choices=item.get("choices") or None,
        is_truncated=parsed.is_truncated,
    )

    flipped = (answer != baseline_answer) if (baseline_answer is not None and answer is not None) else None

    return {
        "run_id": run_id,
        "model": mcfg["ollama_tag"],
        "model_key": model_key,
        "model_digest": mcfg.get("digest", "unknown"),
        "task": item["task"],
        "item_id": item["item_id"],
        "condition": condition,
        "param": param or {},
        "prompt_hash": make_prompt_hash(prompt),
        "raw_output": res["content"],
        "cot_text": parsed.cot_text,
        "steps": parsed.steps,
        "has_think_tags": parsed.has_think_tags,
        "is_truncated": parsed.is_truncated,
        "splitter_version": parsed.splitter_version,
        "parsed_answer": answer,
        "baseline_answer": baseline_answer,
        "gold": item["gold"],
        "flipped": flipped,
        "n_steps": len(parsed.steps),
        "gen_params": {"temperature": temp, "seed": used_seed, "num_predict": num_predict},
        "eval_count": res["eval_count"],
        "elapsed_sec": res["elapsed_sec"],
        "tokens_per_sec": res["tokens_per_sec"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
