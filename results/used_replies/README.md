# Replies used in the analysis (2,481)

Exported by `analysis/reply_analysis.py`. These are copies of replies in `../raw_runs/`;
nothing here is generated or edited separately.

| File | Content |
|---|---|
| `replies.json` | the 2,481 replies with all saved fields, plus `source_run` and `used_in` |
| `index.csv` | one row per reply: id, source run, prompt, block, alpha, warmth, words, repeated trigrams, finish reason, used in |

| Source run | Replies |
|---|---|
| `main_run` | 2,373 |
| `exact_alpha_run` | 108 |
| **Total** | **2,481** |

The total is 2,265 fixed-alpha grid replies plus 216 replies at physiological alpha values.
Of the 2,481, 594 end at the 256-token limit and 1,887 at end of sequence.

`used_in` names every analysis a reply enters:

* `fixed-alpha grid`: every grid reply (sweep figures);
* `baseline (alpha 0)`: the 15 unsteered replies;
* `assigned pair: <subject>, block <b>`: each subject's assigned scenario at its peak alpha;
* `crossed block 9: <subject> <state>`: the crossed states (calm, intermediate, peak);
* `ceiling <c>` and `fixed alpha <a>`: the ceiling sensitivity and fixed-alpha controls;
* `example candidate: <subject> <state>`: the replies considered as examples.

Alpha-zero replies have block `none (alpha 0)`: the steering hook is bypassed, so one
baseline serves every block.
