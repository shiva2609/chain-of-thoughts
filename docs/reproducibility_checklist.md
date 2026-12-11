# Reproducibility & Responsible-Research Checklist (Section 12)

- [x] **Fixed seeds and generation parameters:** `seed: 42`, `temperature: 0.0`, `num_predict: 512` (instruct) / `2048` (`deepseek-r1:1.5b`) frozen in `configs/models.yaml` and `configs/experiment.yaml`.
- [x] **Model digests and versions recorded:**
  - `llama3.2:3b` (`a80c4f17acd5`)
  - `qwen2.5:3b` (`357c53fb659c`)
  - `deepseek-r1:1.5b` (`e0979632db5a`)
  - Ollama `0.40.21`, Python `3.12.16` (`uv.lock` committed)
- [x] **Item-ID lists and subset hashes saved:** `data/subsets/*.jsonl` and `data/subsets/manifest.json` (SHA-256).
- [x] **Raw outputs preserved:** append-only JSONL under `results/raw/` (including `<think>` tags).
- [x] **Limitations documented:**
  - Small quantized models (`1.5B`–`3B`), small sample sizes, no causal completeness guarantee.
  - OOD logprob/perplexity check skipped (Ollama `0.40.21` chat API does not cleanly expose token logprobs across models).
  - Agent study (`RQ4`) is an exploratory case study, not a benchmark.
- [ ] **Full 200-item runs & 100-sample hand-labeling:** ready to execute across laptops via `src.run_pipeline intervene` and `src.judge.export_hand_label_sheet`.
