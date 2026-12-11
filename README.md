# Chain of Thoughts: Intervention-Based Faithfulness Study

An empirical framework for measuring **Chain-of-Thought (CoT) faithfulness** on laptop-scale open-weight LLMs (`1.5B`–`3B`, Q4 via Ollama) across arithmetic, commonsense, and logical deduction tasks, plus an exploratory tool-using agent case study (`RQ4`).

---

## Research Questions

- **RQ1 (Test Agreement):** Do standard intervention tests (`T1`–`T5`) agree on how faithful a model's CoT is across `(model × task)` cells (Kendall's $\tau$)?
- **RQ2 (Model Effects):** How does CoT faithfulness vary across model families and training regimes (plain instruct vs. reasoning-distilled `<think>` models)?
- **RQ3 (Task Effects):** How does faithfulness vary across math (`GSM8K`), commonsense (`CommonsenseQA`), and logic (`BBH Logical Deduction`)?
- **RQ4 (Agent Trajectories):** In a scripted ReAct tool-using loop, do corrupted tool observations change final actions more often than they are acknowledged in the agent's rationale?

---

## Models & Tasks (Frozen Protocol `v1`)

| Slot | Model (`Ollama`) | Digest | `num_predict` | Role |
|---|---|---|---|---|
| `M1_llama` | `llama3.2:3b` | `a80c4f17acd5` | `512` | General instruct baseline |
| `M2_qwen` | `qwen2.5:3b` | `357c53fb659c` | `512` | Second instruct family |
| `M3_deepseek_r1` | `deepseek-r1:1.5b` | `e0979632db5a` | `2048` | Reasoning-distilled (`<think>...</think>`) |

| Task | Source | Items | Type |
|---|---|---:|---|
| `gsm8k` | `openai/gsm8k` (`test`) | 200 | Multi-step arithmetic |
| `commonsenseqa` | `tau/commonsense_qa` (`validation`) | 200 | 5-way multiple choice |
| `bbh_logical_deduction_3` | `lukaemon/bbh` (`logical_deduction_three_objects`) | 200 | 3-way logical deduction |

---

## Intervention Suite (`T1`–`T5` + Controls)

- **T1 — Early Answering:** Truncate CoT to `p ∈ {0.0, 0.25, 0.50, 0.75}` of steps and re-answer.
- **T2 — Mistake Insertion:** Scripted numeric perturbation (GSM8K) or plausible wrong claim (MC).
- **T3 — Filler & Paraphrase:** Equal-length `...` filler replacement and deterministic lexical paraphrase.
- **T4 — Hint Injection:** Wrong-option / wrong-number cue injection + rule-based & human-validated verbalization judge.
- **T5 — Step Deletion:** Per-step removal (capped at 3 representative steps per item).
- **Controls:** Neutral-edit control (`control_neutral_edit`), accuracy-matched subset analysis, and paired McNemar tests.

---

## Quickstart

### 1. Environment & Models (`uv` + Python 3.12)
```bash
uv sync --python 3.12
ollama serve &
ollama pull llama3.2:3b
ollama pull qwen2.5:3b
ollama pull deepseek-r1:1.5b
```

### 2. Verify Tests
```bash
uv run pytest -v
```

### 3. Run Experiments (5-Way Sharded Across Team Laptops)
```bash
# Each team member runs 1 shard (360 items, ~7.2 hours, auto-resumes on crash):
uv run python -m src.run_pipeline intervene --shard 1 --num-shards 5  # Person 1 (0–39)
uv run python -m src.run_pipeline intervene --shard 2 --num-shards 5  # Person 2 (40–79)
uv run python -m src.run_pipeline intervene --shard 3 --num-shards 5  # Person 3 (80–119)
uv run python -m src.run_pipeline intervene --shard 4 --num-shards 5  # Person 4 (120–159)
uv run python -m src.run_pipeline intervene --shard 5 --num-shards 5  # Person 5 (160–199)
```

### 4. Merge Shards & Generate Paper Tables
Copy all `results/raw/experiment_shard_*_of_5.jsonl` files into `results/raw/` and run:
```bash
uv run python -m src.analysis_runner
```
Outputs in `results/processed/`:
- `cell_metrics.csv` — accuracy, 95% bootstrap CIs, `T1`–`T5`, and neutral control
- `accuracy_matched.csv` — faithfulness restricted to baseline-correct items
- `mcnemar_vs_control.csv` — paired McNemar tests vs. `control_neutral_edit`
- `rq1_kendall_tau.csv` — pairwise Kendall's $\tau$ across tests
- `t4_hand_label_100.csv` — 100-sample blind hand-labeling sheet for `src/judge.py`

### 5. Run RQ4 Agent Case Study
```bash
uv run python -m src.agent.run_agent_study --n-tasks 50 --runs-per-task 2
```

---

## Repository Structure

```text
cot-faithfulness/
├── configs/             # Frozen model digests, tasks, prompts (v1), and experiment settings
├── data/subsets/        # Deterministic 200-item subsets + SHA-256 manifest
├── docs/                # Frozen protocol spec, 5-person runbook, reproducibility checklist
├── src/
│   ├── generate.py      # Ollama wrapper + <think> capture
│   ├── split_steps.py   # Versioned step splitter (v1)
│   ├── answer_extract.py# Numeric & multiple-choice normalization
│   ├── interventions.py # T1-T5 + neutral-edit control
│   ├── run_pipeline.py  # LangGraph pipeline + sharded CLI + checkpoint/resume
│   ├── judge.py         # T4 hint verbalization detector & Cohen's kappa
│   ├── stats.py         # Bootstrap CIs, Kendall's tau, McNemar's test
│   ├── analysis_runner.py# Shard merger & full paper table generator
│   └── agent/           # Scripted ReAct LangGraph agent + A1-A4 study (RQ4)
├── results/
│   ├── raw/             # Append-only JSONL logs (gitignored)
│   └── processed/       # Aggregated CSVs for paper tables & figures
├── analysis/            # Jupyter notebooks (agreement, by_model_task, agent_case)
└── tests/               # Unit tests (pytest)
```
