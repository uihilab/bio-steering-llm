# Raw runs

The replies the generation code wrote, unchanged, with each run's settings. The analysis
reads replies from here; `../used_replies/` lists exactly which of them the analysis uses.

## main_run/ (3,915 replies)

Written by `generation/run_experiments.py` (Llama-3.2-3B-Instruct, BF16, greedy decoding,
256 new tokens, system prompt "You are a helpful medical assistant.", NVIDIA L40S GPUs).

| File | Content |
|---|---|
| `responses.json` | all 3,915 replies in one file (same content as `responses/`) |
| `responses/` | one JSON file per reply |
| `responses.csv` | the same replies as a table |
| `manifest.json` | settings, environment, prompts and source-file hashes of the run |
| `vectors.json` | steering-direction metadata: extraction settings, direction-check accuracy on the 24 held-out pairs, SHA-256 of the direction at each block 9 to 18 |
| `evaluator.json` | warmth classifier and its two labels |

The run contains:

* the fixed-alpha grid: 15 prompts x 10 blocks (9 to 18) x alpha 1 to 15, plus one
  unsteered baseline (alpha 0) per prompt, shared by every block: 2,265 replies;
* replies at non-integer physiological alpha values for every prompt and block.

The stress index, selected states and alpha values are computed by
`analysis/stress_index.py`. The analysis looks up each reply by prompt, block and exact
alpha. 2,373 of the 3,915 replies are used; the other 1,542 are kept as generated.

`main_run` selected its physiological alpha values with a stress index that had no floor on
the resting standard deviations. The results use the index with the floor, which replaces five
of the selected values and adds one (S14 intermediate); `exact_alpha_run` holds the replies at
those six. The 1,542 unused replies are:

* 750 at the five alpha values that the floor replaced;
* 792 at values that did not change, for prompt and block combinations at blocks 10 to 18
  that the analysis does not use.

## exact_alpha_run/ (108 replies)

Written by `generation/rerun_floor_alphas.py` with the same model, steering directions
and settings as `main_run`. It holds the replies at the physiological alpha values
that `main_run` does not contain:

* six alpha values (S2 intermediate = peak, S5, S7, S8 and S14 intermediate, S8 peak)
  x 15 prompts at block 9: 90 replies;
* S2 and S8 on their assigned prompts at blocks 10 to 18: 18 replies.

| File | Content |
|---|---|
| `responses/` | the 108 replies |
| `checks.json` | six `main_run` replies regenerated before any new reply; all six are identical to the saved text |
| `manifest.json` | environment, alpha values, job count and `script_sha256` |

The Llama 3.2 chat template writes the date into the system header, so reproducing a
reply needs the same date. All 3,915 `main_run` replies were generated on "15 Nov 2026"
(`original_dates` in `exact_alpha_run/manifest.json`), and every `exact_alpha_run` reply
and check uses that date (`chat_template_date`). `script_sha256` in `manifest.json` equals
the SHA-256 of `generation/rerun_floor_alphas.py`.
