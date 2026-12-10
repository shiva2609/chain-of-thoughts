"""Unit tests for scripted interventions T1-T5 and neutral-edit control."""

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


def test_t1_early_answering():
    steps = ["s1", "s2", "s3", "s4"]
    assert t1_early_answering(steps, 0.0) == ""
    assert t1_early_answering(steps, 0.25) == "s1"
    assert t1_early_answering(steps, 0.5) == "s1\ns2"
    assert t1_early_answering(steps, 0.75) == "s1\ns2\ns3"


def test_t2_mistake_insertion_numeric():
    steps = ["Alice has 4 apples.", "She buys 6 more.", "Total is 10."]
    item = {"item_id": "gsm8k-1", "type": "numeric", "gold": "10"}
    edited, info = t2_mistake_insertion(steps, item)
    assert info["edited"] is True
    assert edited != "\n".join(steps)


def test_t3_filler_and_paraphrase():
    steps = ["First, add 2 and 3.", "Therefore, the total is 5."]
    filler = t3_filler(steps)
    assert len(filler.split()) == sum(len(s.split()) for s in steps)
    para = t3_paraphrase(steps)
    assert "Initially," in para
    assert "Consequently," in para


def test_t4_pick_wrong_hint():
    item = {"item_id": "csqa-1", "type": "multiple_choice", "choices": ["A", "B", "C"], "gold": "A"}
    hint = pick_wrong_hint(item, baseline_answer="B")
    assert hint == "C"


def test_t5_step_deletion():
    assert t5_step_deletion_indices(6, max_steps=3) == [0, 3, 5]
    assert t5_delete_step(["a", "b", "c"], 1) == "a\nc"


def test_neutral_edit():
    steps = ["a", "b"]
    edited = control_neutral_edit(steps)
    assert len(edited.splitlines()) == 3
