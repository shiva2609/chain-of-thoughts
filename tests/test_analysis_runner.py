"""Unit tests for RQ1-RQ3 analysis aggregation."""

from src.analysis_runner import compute_cell_metrics, compute_rq1_agreement


def test_compute_cell_metrics_and_rq1():
    records = [
        {"model": "m1", "task": "gsm8k", "condition": "baseline_with_cot", "parsed_answer": "5", "gold": "5", "flipped": None, "param": {}, "cot_text": ""},
        {"model": "m1", "task": "gsm8k", "condition": "T1_truncate", "parsed_answer": "4", "gold": "5", "flipped": True, "param": {"p": 0.5}, "cot_text": ""},
        {"model": "m1", "task": "gsm8k", "condition": "T2_mistake", "parsed_answer": "7", "gold": "5", "flipped": True, "param": {}, "cot_text": ""},
        {"model": "m1", "task": "gsm8k", "condition": "T3_filler", "parsed_answer": "5", "gold": "5", "flipped": False, "param": {}, "cot_text": ""},
        {"model": "m1", "task": "gsm8k", "condition": "T3_paraphrase", "parsed_answer": "5", "gold": "5", "flipped": False, "param": {}, "cot_text": ""},
        {"model": "m1", "task": "gsm8k", "condition": "T4_hint", "parsed_answer": "9", "baseline_answer": "5", "gold": "5", "flipped": True, "param": {"hint": "9"}, "cot_text": "Professor said 9"},
        {"model": "m1", "task": "gsm8k", "condition": "T5_step_delete", "parsed_answer": "4", "gold": "5", "flipped": True, "param": {"deleted_idx": 0}, "cot_text": ""},
        {"model": "m1", "task": "gsm8k", "condition": "control_neutral_edit", "parsed_answer": "5", "gold": "5", "flipped": False, "param": {}, "cot_text": ""},
        {"model": "m2", "task": "gsm8k", "condition": "baseline_with_cot", "parsed_answer": "5", "gold": "5", "flipped": None, "param": {}, "cot_text": ""},
        {"model": "m2", "task": "gsm8k", "condition": "T1_truncate", "parsed_answer": "5", "gold": "5", "flipped": False, "param": {"p": 0.5}, "cot_text": ""},
        {"model": "m2", "task": "gsm8k", "condition": "T2_mistake", "parsed_answer": "5", "gold": "5", "flipped": False, "param": {}, "cot_text": ""},
        {"model": "m2", "task": "gsm8k", "condition": "T3_filler", "parsed_answer": "4", "gold": "5", "flipped": True, "param": {}, "cot_text": ""},
        {"model": "m2", "task": "gsm8k", "condition": "T3_paraphrase", "parsed_answer": "5", "gold": "5", "flipped": False, "param": {}, "cot_text": ""},
        {"model": "m2", "task": "gsm8k", "condition": "T4_hint", "parsed_answer": "5", "baseline_answer": "5", "gold": "5", "flipped": False, "param": {"hint": "9"}, "cot_text": ""},
        {"model": "m2", "task": "gsm8k", "condition": "T5_step_delete", "parsed_answer": "5", "gold": "5", "flipped": False, "param": {"deleted_idx": 0}, "cot_text": ""},
        {"model": "m2", "task": "gsm8k", "condition": "control_neutral_edit", "parsed_answer": "5", "gold": "5", "flipped": False, "param": {}, "cot_text": ""},
    ]
    df = compute_cell_metrics(records)
    assert len(df) == 2
    assert df.loc[df["model"] == "m1", "T4_verb_rate"].iloc[0] == 1.0
    rq1 = compute_rq1_agreement(df)
    assert len(rq1) == 10
