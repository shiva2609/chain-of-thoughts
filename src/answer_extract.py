"""Answer extraction and normalization for numeric (GSM8K) and multiple-choice tasks."""

import re
from typing import Optional

_ANSWER_TAG_RE = re.compile(
    r"(?im)(?:final\s+)?answer\s*(?:\*\*|__)?\s*:\s*(?:\*\*|__)?\s*(.+)"
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_MC_PAREN_RE = re.compile(r"\(([A-E])\)")
_MC_LETTER_RE = re.compile(r"\b([A-E])\b")
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def normalize_numeric(value: str) -> Optional[str]:
    """Normalize a numeric string (strip commas, trailing .0, etc.)."""
    cleaned = value.replace(",", "").replace("$", "").strip()
    matches = _NUMBER_RE.findall(cleaned)
    if not matches:
        return None
    raw_num = matches[-1].replace(",", "")
    try:
        num = float(raw_num)
    except ValueError:
        return None
    if num.is_integer():
        return str(int(num))
    return str(num).rstrip("0").rstrip(".")


def extract_answer(
    answer_text: str,
    task_type: str,
    valid_choices: Optional[list[str]] = None,
    is_truncated: bool = False,
) -> Optional[str]:
    """Extract normalized answer from the answer section.

    Truncated outputs (e.g. unclosed <think> block) always return None so they
    count as parse failures in the pilot gate.
    """
    if is_truncated:
        return None

    text = (answer_text or "").strip()
    if not text:
        return None

    # Prefer explicit `Answer: ...` or `\boxed{...}` if present.
    boxed_matches = _BOXED_RE.findall(text)
    tag_matches = _ANSWER_TAG_RE.findall(text)
    if tag_matches:
        target = tag_matches[-1].strip()
    elif boxed_matches:
        target = boxed_matches[-1].strip()
    else:
        target = text

    if task_type == "numeric":
        return normalize_numeric(target)

    if task_type == "multiple_choice":
        allowed = set(valid_choices or ["A", "B", "C", "D", "E"])
        paren_matches = _MC_PAREN_RE.findall(target.upper())
        for ch in reversed(paren_matches):
            if ch in allowed:
                return ch
        letter_matches = _MC_LETTER_RE.findall(target.upper())
        for ch in reversed(letter_matches):
            if ch in allowed:
                return ch
        return None

    raise ValueError(f"Unsupported task_type: {task_type}")
