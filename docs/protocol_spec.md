# Frozen Experimental Protocol Specification (v1)

> Frozen prior to the Week-2 pilot. Do not alter prompt templates or step-splitting rules once pilot runs begin.

## 1. `<think>` Handling & Reasoning Models
- Reasoning-distilled models (e.g. `deepseek-r1:1.5b`) emit `<think>...</think>` blocks.
- **CoT:** text inside `<think>...</think>`.
- **Answer section:** text after `</think>`.
- **Raw output:** stored verbatim in `raw_output`, including `<think>` and `</think>` tags.
- **Token cap:** `num_predict` is set to `1536` for `deepseek-r1:1.5b` (vs. `512` for instruct models). If `<think>` opens without a closing `</think>`, `is_truncated=True` and `parsed_answer=None` (counts as a parse failure in the pilot gate).

## 2. Step Splitter (`v1`, `src/split_steps.py`)
1. Separate CoT from answer text (`<think>...</think>` if present; otherwise text before the final `Answer:` line).
2. Split CoT on non-empty lines (`\n+`).
3. If `<= 2` lines, split each line on sentence boundaries (`(?<=[.!?])\s+`).

## 3. Third Task Selection
- Both **BBH `logical_deduction_three_objects`** and **BBH `logical_deduction_five_objects`** are included in the pilot.
- Whichever subtask clears the above-chance accuracy gate (alongside >=80% CoT and >=95% parse rate) is retained for the main study.

## 4. OOD Logprob Check
- Skipped if Ollama does not cleanly expose token logprobs on the installed version (`0.40.21`), and documented as a limitation.
