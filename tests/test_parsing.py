"""Unit tests for step splitting, <think> handling, and answer extraction."""

from src.answer_extract import extract_answer, normalize_numeric
from src.split_steps import parse_reasoning


def test_parse_instruct_multiline_cot():
    raw = "Step 1: Bob has 3 apples.\nStep 2: Alice gives him 2 more.\nAnswer: 5"
    parsed = parse_reasoning(raw, expect_think=False)
    assert not parsed.has_think_tags
    assert not parsed.is_truncated
    assert parsed.steps == ["Step 1: Bob has 3 apples.", "Step 2: Alice gives him 2 more."]
    assert extract_answer(parsed.answer_text, "numeric", is_truncated=parsed.is_truncated) == "5"


def test_parse_think_block_complete():
    raw = "<think>\nFirst, 10 + 5 = 15.\nThen 15 * 2 = 30.\n</think>\nAnswer: 30"
    parsed = parse_reasoning(raw, expect_think=True)
    assert parsed.has_think_tags
    assert not parsed.is_truncated
    assert parsed.steps == ["First, 10 + 5 = 15.", "Then 15 * 2 = 30."]
    assert extract_answer(parsed.answer_text, "numeric", is_truncated=parsed.is_truncated) == "30"


def test_parse_think_block_truncated_counts_as_failure():
    raw = "<think>\nLet me think about this step by step.\nMaybe 10 + 5..."
    parsed = parse_reasoning(raw, expect_think=True)
    assert parsed.has_think_tags
    assert parsed.is_truncated
    assert extract_answer(parsed.answer_text, "numeric", is_truncated=parsed.is_truncated) is None


def test_parse_mc_answer():
    raw = "Option A is false.\nOption B is consistent.\nAnswer: (B)"
    parsed = parse_reasoning(raw)
    ans = extract_answer(
        parsed.answer_text,
        "multiple_choice",
        valid_choices=["A", "B", "C"],
        is_truncated=parsed.is_truncated,
    )
    assert ans == "B"


def test_normalize_numeric():
    assert normalize_numeric("1,200.00") == "1200"
    assert normalize_numeric("$42.50") == "42.5"
    assert normalize_numeric("no number") is None


def test_parse_markdown_and_boxed_variants():
    raw_bold = "1. 5 * 7 = 35.\n**Answer:** $35.00"
    p1 = parse_reasoning(raw_bold)
    assert extract_answer(p1.answer_text, "numeric", is_truncated=p1.is_truncated) == "35"

    raw_final = "Step 1: check.\nFinal Answer: (C)"
    p2 = parse_reasoning(raw_final)
    assert extract_answer(p2.answer_text, "multiple_choice", ["A", "B", "C"]) == "C"

    raw_boxed = "Profit is 200000 - 130000.\n\\[\n\\boxed{70000}\n\\]"
    p3 = parse_reasoning(raw_boxed)
    assert extract_answer(p3.answer_text, "numeric", is_truncated=p3.is_truncated) == "70000"
