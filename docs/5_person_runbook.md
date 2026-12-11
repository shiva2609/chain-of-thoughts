# 5-Person Compute & Analysis Runbook

Total workload: `3` models × `3` tasks × `200` items = `1,800` items (~`360` items / ~`7.2` hours per laptop).

## Step 1: Each Person Setup (once)
```bash
cd cot-faithfulness
uv sync --python 3.12
ollama serve &
ollama pull llama3.2:3b && ollama pull qwen2.5:3b && ollama pull deepseek-r1:1.5b
```

## Step 2: Run Your Shard (overnight, auto-resumes on crash)
- **Person 1 (items `0–39`):**
  ```bash
  uv run python -m src.run_pipeline intervene --shard 1 --num-shards 5
  ```
- **Person 2 (items `40–79`):**
  ```bash
  uv run python -m src.run_pipeline intervene --shard 2 --num-shards 5
  ```
- **Person 3 (items `80–119`):**
  ```bash
  uv run python -m src.run_pipeline intervene --shard 3 --num-shards 5
  ```
- **Person 4 (items `120–159`):**
  ```bash
  uv run python -m src.run_pipeline intervene --shard 4 --num-shards 5
  ```
- **Person 5 (items `160–199`):**
  ```bash
  uv run python -m src.run_pipeline intervene --shard 5 --num-shards 5
  ```

Each person writes to `results/raw/experiment_shard_<k>_of_5.jsonl`.

## Step 3: Merge & Generate All Paper Tables
Copy all 5 `results/raw/experiment_shard_*_of_5.jsonl` files into one machine's `results/raw/` directory and run:
```bash
uv run python -m src.analysis_runner
```
This automatically deduplicates all shards and outputs to `results/processed/`:
- `cell_metrics.csv` (accuracy + 95% CIs, `T1`–`T5`, neutral control)
- `accuracy_matched.csv` (faithfulness restricted to baseline-correct items)
- `mcnemar_vs_control.csv` (paired McNemar tests vs. `control_neutral_edit`)
- `rq1_kendall_tau.csv` (Kendall's `τ` agreement across tests)
- `t4_hand_label_100.csv` (100-sample blind hand-labeling sheet for `src/judge.py`)
