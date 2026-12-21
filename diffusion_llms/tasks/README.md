# Evaluation tasks

Task configs for lm-evaluation-harness. `scripts/run_benchmark.py` loads them from this folder.

| Task | Config | Dataset |
|---|---|---|
| `gsm8k` | `gsm8k/gsm8k.yaml` | `openai/gsm8k` (main) |
| `math500` | `math500/math500.yaml` | `HuggingFaceH4/MATH-500` |
| `humaneval` | `humaneval/humaneval.yaml` | `openai/openai_humaneval` |
| `mbpp` | `mbpp/mbpp.yaml` | `google-research-datasets/mbpp` (full) |

`humaneval/humaneval_instruct.yaml` defines `humaneval_instruct_local`. No script in this repo uses it.

Each `utils.py` holds the prompt and answer-processing functions that its config refers to.
