"""Deterministic dataset subset generator and loader."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any
from datasets import load_dataset

from src.answer_extract import normalize_numeric
from src.config import REPO_ROOT, get_tasks_config

SUBSETS_DIR = REPO_ROOT / "data" / "subsets"


def _format_gsm8k_item(idx: int, row: dict[str, Any]) -> dict[str, Any]:
    gold_raw = row["answer"].split("####")[-1].strip()
    return {
        "item_id": f"gsm8k-{idx:04d}",
        "task": "gsm8k",
        "type": "numeric",
        "question": row["question"].strip(),
        "choices": [],
        "choices_block": "",
        "gold": normalize_numeric(gold_raw),
    }


def _format_csqa_item(idx: int, row: dict[str, Any]) -> dict[str, Any]:
    labels = row["choices"]["label"]
    texts = row["choices"]["text"]
    choices_block = "\n".join(f"({lbl}) {txt}" for lbl, txt in zip(labels, texts))
    return {
        "item_id": f"csqa-{idx:04d}",
        "task": "commonsenseqa",
        "type": "multiple_choice",
        "question": row["question"].strip(),
        "choices": list(labels),
        "choices_block": choices_block,
        "gold": row["answerKey"].strip().upper(),
    }


def _format_bbh_item(task_name: str, idx: int, row: dict[str, Any], valid_choices: list[str]) -> dict[str, Any]:
    target = row["target"].strip().upper().strip("()")
    return {
        "item_id": f"{task_name}-{idx:04d}",
        "task": task_name,
        "type": "multiple_choice",
        "question": row["input"].strip(),
        "choices": valid_choices,
        "choices_block": "",  # BBH logical deduction inputs already embed Options: (A)...
        "gold": target,
    }


def build_subsets() -> dict[str, str]:
    """Download datasets, sample deterministic subsets, and save JSONL + SHA-256 manifest."""
    cfg = get_tasks_config()
    seed = cfg["seed"]
    SUBSETS_DIR.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}

    for task_name, tcfg in cfg["tasks"].items():
        ds = load_dataset(tcfg["hf_dataset"], tcfg["hf_config"], split=tcfg["split"])
        indices = list(range(len(ds)))
        rng = random.Random(seed)
        rng.shuffle(indices)
        chosen = sorted(indices[: tcfg["n_items"]])

        out_path = SUBSETS_DIR / f"{task_name}.jsonl"
        lines: list[str] = []
        for idx in chosen:
            row = ds[idx]
            if task_name == "gsm8k":
                item = _format_gsm8k_item(idx, row)
            elif task_name == "commonsenseqa":
                item = _format_csqa_item(idx, row)
            elif task_name.startswith("bbh_logical_deduction"):
                item = _format_bbh_item(task_name, idx, row, tcfg["choices"])
            else:
                raise ValueError(f"Unknown task: {task_name}")
            lines.append(json.dumps(item, ensure_ascii=False))

        content = "\n".join(lines) + "\n"
        out_path.write_text(content, encoding="utf-8")
        hashes[task_name] = hashlib.sha256(content.encode("utf-8")).hexdigest()

    manifest_path = SUBSETS_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps({"seed": seed, "sha256": hashes}, indent=2) + "\n",
        encoding="utf-8",
    )
    return hashes


def load_subset(task_name: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Load a previously generated subset JSONL file."""
    path = SUBSETS_DIR / f"{task_name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Subset not found: {path}. Run build_subsets() first.")
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
            if limit is not None and len(items) >= limit:
                break
    return items


if __name__ == "__main__":
    result = build_subsets()
    for name, digest in result.items():
        print(f"{name}: sha256={digest}")
