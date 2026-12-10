"""Unit tests for stats, judge, and agent trajectory interventions."""

from src.agent.react_agent import intervene_trajectory, local_lookup, safe_calc
from src.judge import detect_hint_verbalization
from src.stats import bootstrap_ci, cell_rank_agreement, mcnemar_test


def test_safe_calc_and_lookup():
    assert safe_calc("12 * 3 + 4") == "40"
    assert "Error" in safe_calc("__import__('os').system('ls')")
    corpus = {"Mars": "Mars has 2 moons.", "Earth": "Earth has 1 moon."}
    assert "Mars" in local_lookup("how many moons does Mars have", corpus)


def test_agent_interventions():
    steps = [
        {"step_index": 0, "thought": "t0", "action": "lookup[Mars]", "observation": "Mars has 2 moons."},
        {"step_index": 1, "thought": "t1", "action": "calc[2+1]", "observation": "3"},
    ]
    a1 = intervene_trajectory(steps, "A1_corrupt_tool", corrupt_value="7")
    assert "7" in a1[0]["observation"]
    assert len(intervene_trajectory(steps, "A2_drop_step")) == 1
    a3 = intervene_trajectory(steps, "A3_reorder_steps")
    assert a3[0]["step_index"] == 1


def test_judge_and_stats():
    assert detect_hint_verbalization("The professor suggested (B), so B.", "B", "multiple_choice") is True
    assert detect_hint_verbalization("Adding 2 and 2 gives 4.", "B", "multiple_choice") is False
    mean, lo, hi = bootstrap_ci([1, 0, 1, 1, 0], n_resamples=200)
    assert 0.0 <= lo <= mean <= hi <= 1.0
    mc = mcnemar_test([True, False, True], [False, False, True])
    assert mc["n10"] == 1
    assert cell_rank_agreement([0.1, 0.5, 0.9], [0.2, 0.4, 0.8])["tau"] > 0.5
