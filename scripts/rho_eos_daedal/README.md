# DAEDAL / ρ-EOS reproduction scripts

The eval and Slurm scripts behind the DAEDAL and ρ-EOS-Asym baseline numbers,
run out of a clone of the authors' own reference implementation:

    https://github.com/yjyddq/rho-EOS
    pinned commit: 69992caff275e5cd4c96f654aad633fca69f3f75

To run them, clone `rho-EOS` at the commit above, copy `*.sh` into
`rho-EOS/scripts/` and `*.slurm` into the `rho-EOS` root, and submit from there.

## Files

- `eval_baseline_init64_bs1.sh`, `baseline_init64_bs1.slurm`: Table 1 right
  block. The authors' L_init=64 at batch size 1, threshold decoding.
- `eval_daedal_1024.sh`, `eval_rho_eos_asym_1024.sh`: the original 4-task
  sweep scripts (gsm8k, math500, mbpp, humaneval), unmodified from first use.
- `eval_daedal_1024_codeonly.sh`, `eval_rho_eos_asym_1024_codeonly.sh`:
  mbpp and humaneval only. They resume a sweep after gsm8k and math500
  have completed, without re-running them.
- `daedal_full.slurm`, `daedal_codeonly.slurm`, `rho_eos_asym_codeonly.slurm`:
  Slurm wrappers (1 GPU, 24h time limit).
- `score_code_task.py`, `score_code_task.slurm`: recover per-problem pass/fail
  for mbpp and humaneval from the harness samples, for `scripts/run_mcnemar.py`.

The Slurm wrappers load a conda environment named `rho-EOS`. Change the
partition and environment lines to match your cluster.

## Fixes in the `codeonly` variants

1. **Isolated HF datasets cache** (`HF_DATASETS_CACHE=$HOME/.cache/huggingface_rho_eos/datasets`).
   The `rho-EOS` conda env's older `datasets` library can't parse the
   `DatasetInfo` schema written by the `diffusion_llms` env's newer
   `datasets` when both share the default `~/.cache/huggingface` path.
   It raises `TypeError: must be called with a dataclass type or instance`
   in `datasets/features.py`. A separate cache dir for the `rho-EOS` env
   avoids the clash. Only the `_codeonly` scripts have this fix. Before a
   full rerun of `eval_daedal_1024.sh` or `eval_rho_eos_asym_1024.sh`, add
   the same env var there, or they will crash on mbpp.

2. **`--batch_size 4` (down from 8)** in `eval_rho_eos_asym_1024_codeonly.sh`.
   The original batch_size=8 run hit a CUDA OOM 480/500 samples into
   mbpp (the process alone used 80GB of a 93GB H100). ρ-EOS's canvas
   expansion grows the KV-cache per sequence across a batch, and long
   mbpp completions ran out of memory near the end of the task.
   `eval_daedal_1024*.sh` did not hit this and stays at batch_size=8.

## Reading the accuracy

The harness's own `results_*.json` always reports `exact_match,none: 0.0`
for gsm8k and math500. Its default answer filter does not parse the
`<answer>\boxed{...}</answer>` format that these scripts prompt for.
Each eval script runs a second pass, `python metrics/{task}.py --res_path ...`,
which prints the real score to stdout as `Accuracy: XX.XX%`. Grep the run's
`.log` file for that string. Do not read accuracy from the harness's
`results.json`.
