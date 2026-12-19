# Bio-steering: physiologically gated empathy steering of an LLM

A subject-adaptive stress index computed from wearable recordings (WESAD) sets the strength
`alpha = clamp(Z_stress, 0, 6)` of a supportive-language direction added to one decoder block
of Llama-3.2-3B-Instruct during generation. Warmth is scored with a zero-shot classifier
(facebook/bart-large-mnli).

All results can be recomputed on a CPU from the saved replies in this repository.

## Contents

```
analysis/              scripts that recompute every result and figure (CPU)
results/
  raw_runs/            every generated reply, unchanged, with run settings
    main_run/            3,915 replies: fixed-alpha grid and physiological replies
    exact_alpha_run/     108 replies at physiological alpha values missing from main_run
  used_replies/        the 2,481 replies the analysis uses, each with where it is used
  analysis/            outputs of analysis/ (JSON and Markdown)
  figures/             outputs of analysis/make_figures.py
data/
  physiology/          per-window features of the 15 WESAD subjects
  prompts/             the 15 synthetic health scenarios
  contrastive_pairs/   56 training and 24 held-out response pairs for the steering direction
generation/            GPU code that generated the replies in results/raw_runs/, and the script
                       that builds the WESAD features
```

## Reproduce the results

```bash
python -m pip install -r requirements.txt
python analysis/stress_index.py     # stress index (under a minute)
python analysis/reply_analysis.py   # reply-based results (a few minutes)
python analysis/make_figures.py     # figures into results/figures/
```

`reply_analysis.py` takes a few minutes because the length-matched control re-scores cut
baseline text with the classifier; `--no-rescore` skips it. The figures are drawn in Arial.

| Result | Script | Output (`results/analysis/`) |
|---|---|---|
| Weights, variance floors, Z_stress distribution, per-subject AUC, selected states, unseen resting windows, stability over 2,000 redraws | `stress_index.py` | `stress_index.json` |
| Assigned subject-scenario pairs at block 9 | `reply_analysis.py` | `reply_analysis.json`: `assigned_pairs_block9` |
| Assigned pairs at every block, 9 to 18 | `reply_analysis.py` | `blocks` |
| Length-matched control (baseline cut to the steered length) | `reply_analysis.py` | `length_matched` |
| Crossed states, alpha ceilings, fixed-alpha controls | `reply_analysis.py` | `crossed` |
| Fixed-alpha sweep | `reply_analysis.py`, `make_figures.py` | `sweep` |
| Example selection | `reply_analysis.py` | `examples` |
| Generation and termination counts | `reply_analysis.py` | `generations` |

## The two sets of replies

* `results/raw_runs/` holds the replies the generation code wrote, unchanged. `main_run` has
  3,915 replies; `exact_alpha_run` has 108, generated with the same model, directions and
  settings after reproducing six `main_run` replies exactly. The second run was needed because
  `main_run` selected its physiological alpha values without the variance floor. See
  `results/raw_runs/README.md`.
* `results/used_replies/` holds the 2,481 replies the results come from: 2,373 from
  `main_run` and 108 from `exact_alpha_run`. `index.csv` lists each one with its prompt, block,
  alpha, scores and every analysis that uses it. See `results/used_replies/README.md`.

The analysis reads only `raw_runs/`, finds each reply by prompt, block and exact alpha, and
writes `used_replies/` as an export of what it used.

## Data

* `data/physiology/windows.json`: the seven features (tonic and phasic EDA, heart rate, HRV
  as RMSSD, respiratory rate, EMG RMS, temperature) of 434 sixty-second windows (282 rest,
  152 stress) from the chest (RespiBAN) recordings of 15 WESAD subjects. `balanced: true`
  marks the 304 windows (152 rest, 152 stress) the stress index uses; the remaining resting
  windows are used for the stability analysis. The file is derived from WESAD and contains
  no raw signals. `generation/export_windows.py` rebuilds it from the recordings.
* The WESAD recordings themselves are not included. They are available from the
  [dataset's authors](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html), whose terms
  also apply to the derived features in `data/physiology/`:

  > You may use this data for scientific, non-commercial purposes, provided that you give credit
  > to the owners when publishing any work based on this data.

  Citation: Philip Schmidt, Attila Reiss, Robert Duerichen, Claus Marberger and Kristof Van
  Laerhoven, "Introducing WESAD, a multimodal dataset for Wearable Stress and Affect Detection",
  ICMI 2018, Boulder, USA, 2018. https://doi.org/10.1145/3242969.3242985
* The seven stress-index weights (`analysis/common.py`) are fixed cohort coefficients and are
  used as constants.
* `data/prompts/evaluation_prompts.json`: the 15 synthetic scenarios; each subject is assigned
  the scenario with the same ID.
* `data/contrastive_pairs/`: supportive and contrasting response pairs used to extract the
  steering direction (text source recorded in `dataset_summary.json`).

## Models

* `meta-llama/Llama-3.2-3B-Instruct` (gated on Hugging Face): generation, BF16, greedy, 256 new tokens.
* `facebook/bart-large-mnli`: warmth, the target-label score of a two-label zero-shot
  classification, times 100.

To regenerate replies on a GPU, see `generation/README.md`.

## License

Code: MIT (see `LICENSE`). The MIT license does not cover the WESAD-derived features in
`data/physiology/`. They remain subject to the WESAD terms of use: scientific, non-commercial
use, with credit to the dataset's owners (see [Data](#data)).
