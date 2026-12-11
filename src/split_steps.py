"""Versioned step splitter and <think> extractor (v1 — frozen before pilot)."""

from dataclasses import dataclass
import re

SPLITTER_VERSION = "v1"

_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_THINK_FULL_RE = re.compile(r"<think>(.*?)</think>(.*)", re.DOTALL | re.IGNORECASE)
_ANSWER_LINE_RE = re.compile(
    r"(?im)^\s*(?:\*\*|__)?(?:final\s+)?answer\s*(?:\*\*|__)?\s*:\s*(?:\*\*|__)?.*$"
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ParsedReasoning:
    """Structured split of a raw model output into CoT steps and answer text."""

    cot_text: str
    answer_text: str
    steps: list[str]
    has_think_tags: bool
    is_truncated: bool
    splitter_version: str = SPLITTER_VERSION


def extract_cot_and_answer(raw_output: str, expect_think: bool = False) -> tuple[str, str, bool, bool]:
    """Separate CoT text from answer text, handling <think>...</think> blocks.

    Returns (cot_text, answer_text, has_think_tags, is_truncated).
    """
    text = raw_output or ""
    match = _THINK_FULL_RE.search(text)
    if match:
        cot_text = match.group(1).strip()
        answer_text = match.group(2).strip()
        return cot_text, answer_text, True, False

    if _THINK_OPEN_RE.search(text):
        # <think> opened without closing </think>: truncated before answer.
        after_open = _THINK_OPEN_RE.split(text, maxsplit=1)[1].strip()
        return after_open, "", True, True

    if expect_think:
        # Reasoning model omitted <think> tags; fall back to Answer: boundary.
        pass

    matches = list(_ANSWER_LINE_RE.finditer(text))
    if matches:
        last_match = matches[-1]
        cot_text = text[: last_match.start()].strip()
        answer_text = text[last_match.start() :].strip()
        return cot_text, answer_text, False, False

    boxed_matches = list(_BOXED_RE.finditer(text))
    if boxed_matches:
        last_box = boxed_matches[-1]
        cot_text = text[: last_box.start()].strip()
        answer_text = last_box.group(0).strip()
        return cot_text, answer_text, False, False

    return text.strip(), "", False, False


def split_steps(cot_text: str) -> list[str]:
    """Split CoT text into discrete reasoning steps (v1)."""
    cleaned = (cot_text or "").strip()
    if not cleaned:
        return []

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) > 2:
        return lines

    # Single- or two-paragraph CoT: split into sentences.
    sentences: list[str] = []
    for line in lines:
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(line) if p.strip()]
        sentences.extend(parts)
    return sentences


def parse_reasoning(raw_output: str, expect_think: bool = False) -> ParsedReasoning:
    """Parse raw model output into CoT text, answer text, and discrete steps."""
    cot_text, answer_text, has_think, is_truncated = extract_cot_and_answer(
        raw_output, expect_think=expect_think
    )
    steps = split_steps(cot_text)
    return ParsedReasoning(
        cot_text=cot_text,
        answer_text=answer_text,
        steps=steps,
        has_think_tags=has_think,
        is_truncated=is_truncated,
    )
