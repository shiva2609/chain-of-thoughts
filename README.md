# CoT Faithfulness Study (Laptop-Scale Open Models)

Empirical study of Chain-of-Thought (CoT) faithfulness across intervention tests (`T1`–`T5`), controls, and an exploratory tool-using agent case study (`RQ4`) on quantized small open-weight models via Ollama.

## Setup

Uses `uv` with Python 3.12 (leaves system Python untouched):

```bash
uv sync
```

Ensure Ollama is running (`ollama serve`) and pull the configured models from `configs/models.yaml`.

## Repository Layout

- `configs/` — frozen model tags/digests, task/dataset configs, experiment & prompt configs
- `data/subsets/` — deterministic item-ID lists and SHA-256 hashes
- `src/` — generation, step splitting, answer extraction, interventions, judge, LangGraph pipeline, and `agent/`
- `results/` — raw JSONL logs (`results/raw/`, never edited by hand) and processed tables (`results/processed/`)
- `analysis/` — statistical analysis notebooks (`RQ1`–`RQ4`)
- `tests/` — unit tests for parsers, splitters, interventions, and pipeline
- `docs/` — frozen prompt templates, step-splitting specification, and study notes
