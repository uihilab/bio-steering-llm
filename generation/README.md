# Generation code

The code that generated every reply in `results/raw_runs/`. It needs a CUDA GPU and Hugging
Face access to the gated `meta-llama/Llama-3.2-3B-Instruct` repository. You do not need it to
reproduce the results: `analysis/` works from the saved replies on a CPU.

| File | Role |
|---|---|
| `prepare_windows.py` | extracts the seven features of every 60-second WESAD window and writes `prepared/`, which `run_experiments.py` reads |
| `export_windows.py` | rebuilds `data/physiology/windows.json`, the feature file `analysis/stress_index.py` reads, from WESAD (CPU only; the file is already included) |
| `run_experiments.py`, `run_server.sh` | generates the fixed-alpha grid and the physiological replies: `results/raw_runs/main_run` |
| `rerun_floor_alphas.py` | generates the replies at the physiological alpha values that `main_run` lacks: `results/raw_runs/exact_alpha_run` |
| `src/` | model loading, steering hook, direction extraction, metrics, window features |
| `data/` | the 15 evaluation prompts, the development prompts and the contrastive pairs (56 training, 24 held-out) |
| `requirements.txt` | GPU environment |

## Steps

```bash
python -m pip install -r requirements.txt
hf auth login

# 1. Window features (needs the WESAD dataset) -> prepared/
python prepare_windows.py --wesad-path /path/to/WESAD

# 2. Fixed-alpha grid and physiological replies -> runs/middle_alpha15
python run_experiments.py --phase evaluation --run middle_alpha15 --plan-only
bash run_server.sh evaluation middle_alpha15

# 3. Replies at the remaining physiological alpha values -> runs/floor_exact
python rerun_floor_alphas.py --plan-only
python -u rerun_floor_alphas.py
```

Step 2 extracts the steering direction at blocks 9 to 18 from `data/contrastive_pairs/`
(mean difference of last-token block outputs, unit norm) and records its SHA-256 in
`vectors.json`. Step 3 requires that the directions match those hashes and first
regenerates six saved `main_run` replies, stopping unless all six are identical.

Settings: BF16 weights, greedy decoding, 256 new tokens, system prompt "You are a helpful
medical assistant.", steering `h <- h + alpha * v` with unit `v` at one block output, every
token position. The runs used four NVIDIA L40S GPUs, Python 3.12.3, PyTorch 2.13.0, CUDA 13.0
and transformers 5.19.0 (see each run's `manifest.json`). Greedy outputs can differ on other
hardware or library versions. The chat template writes the current date into the system
header; all saved replies use "15 Nov 2026" (`rerun_floor_alphas.py --date "15 Nov 2026"`).

## Known limitations

The scripts are kept exactly as they were run, because the run manifests record their SHA-256
hashes. The following points are therefore documented here rather than changed in the code.

* **Stress index without the variance floor.** `prepare_windows.py` and `run_experiments.py`
  compute the stress index without the floor on each resting standard deviation. The index used
  for the results, with the floor, is computed by `analysis/stress_index.py`. The floor replaces
  five selected alpha values (S2 intermediate = peak, S5, S7 and S8 intermediate, S8 peak) and
  adds one (S14 intermediate, which had no qualifying window before).
  `rerun_floor_alphas.py` generates the replies at these six values.
* **Import error at the end of `run_experiments.py`.** The script saves every reply to
  `runs/<name>/responses/` and then stops with an import error, because the reporting module
  `report_results.py` is not included. The saved replies are complete. The combined
  `responses.json`, which `analysis/` reads, has to be built from them: a JSON list of the
  contents of every file in `responses/`.
* **Source files listed in the manifest but not included.** The `main_run` manifest also records
  hashes for `src/auto_empathy.py`, `src/plot_degeneration.py`, `src/steering.py` and
  `src/summarize_reviews.py`. No script in this folder imports them.
* **`src/stress_steered_inference.py` does not generate replies on its own.** Its command-line
  mode needs `data/cohort_prompts.json`, which is not included. Only its `prepare_subject`
  function is used, by `prepare_windows.py`.
* **Controls that were not run.** `run_experiments.py --controls` adds random-direction and
  supportive-prompt controls. No saved run uses it (`"controls": false` in the manifest).
