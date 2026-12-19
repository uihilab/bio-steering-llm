"""Reply-based results, recomputed from the raw runs.

The assigned subject-scenario pairs at every block, the length-matched control, the crossed
states and alpha ceilings, the fixed-alpha controls and sweep, the example selection, the
generation counts, and the export of every reply used (results/used_replies/). Every
physiological alpha must find a reply at exactly that alpha; the script stops otherwise.

    python analysis/reply_analysis.py [--no-rescore]

--no-rescore skips the length-matched control, which re-scores cut baseline text with
facebook/bart-large-mnli on CPU (a few minutes).
"""
import argparse
import csv
from collections import Counter

import numpy as np

from common import (CAP, LAYERS, OUT, REPLIES_OUT, WARMTH_LABELS, Replies, clamp, paired_summary, stress_index,
                    write_json)
from text_cuts import cut_sentences, cut_words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-rescore', action='store_true')
    args = ap.parse_args()
    ids, subj, _ = stress_index()
    rp = Replies()

    def alpha(s, state, cap=CAP):
        w = subj[s]['states'][state]
        return None if w is None else min(max(w['z_stress'], 0.0), cap)

    base = {p: rp.get(p, 9, 0.0, 'baseline (alpha 0)') for p in ids}
    res = {}

    # Assigned pairs: each subject's assigned scenario at its peak-window alpha, every block.
    blocks = {}
    for L in LAYERS:
        rows = []
        for s in ids:
            a = alpha(s, 'peak_stress')
            r = rp.get(s, L, a, f'assigned pair: {s}, block {L}')
            rows.append({'subject': s, 'peak_z': subj[s]['states']['peak_stress']['z_stress'], 'alpha': a,
                         'baseline': base[s]['warmth'], 'steered': r['warmth'], 'change': r['warmth'] - base[s]['warmth'],
                         'words': r['word_count'], 'baseline_words': base[s]['word_count'], 'response_id': r['id']})
        blocks[str(L)] = {'warmth': float(np.mean([x['steered'] for x in rows])),
                          'change': float(np.mean([x['change'] for x in rows])),
                          'words': float(np.mean([x['words'] for x in rows])),
                          'n_increase': int(sum(x['change'] > 0 for x in rows)),
                          'warmth_stats': paired_summary([x['baseline'] for x in rows], [x['steered'] for x in rows]),
                          'rows': rows}
    res['assigned_pairs_block9'] = blocks['9']['rows']
    res['blocks'] = blocks
    res['baseline'] = {'warmth': float(np.mean([base[p]['warmth'] for p in ids])),
                       'words': float(np.mean([base[p]['word_count'] for p in ids])),
                       'all_reach_limit': all(base[p]['generation']['finish_reason'] == 'length' for p in ids)}

    # Crossed states at block nine: every subject state with every scenario.
    crossed = {}
    for state in ('calm', 'intermediate', 'peak_stress'):
        per = [np.mean([rp.get(p, 9, alpha(s, state), f'crossed block 9: {s} {state}')['warmth'] for p in ids])
               for s in ids if alpha(s, state) is not None]
        crossed[state] = {'mean': float(np.mean(per)), 'n_subjects': len(per)}
    crossed['caps'] = {str(c): float(np.mean([np.mean([rp.get(p, 9, alpha(s, 'peak_stress', c), f'ceiling {c}')['warmth']
                                                       for p in ids]) for s in ids])) for c in (2, 3, 4, 6)}
    crossed['fixed'] = {str(a): float(np.mean([rp.get(p, 9, float(a), f'fixed alpha {a}')['warmth'] for p in ids]))
                        for a in (2, 6)}
    crossed['capped_peaks'] = sum(alpha(s, 'peak_stress') == CAP for s in ids)
    res['crossed'] = crossed

    # Fixed-alpha sweep: highest-warmth condition and selected conditions.
    gm = lambda L, a, k: float(np.mean([rp.get(p, L, float(a))[k] for p in ids]))
    sweep = {f'block{L}_alpha{a}': {'warmth': gm(L, a, 'warmth'), 'words': gm(L, a, 'word_count')}
             for L in LAYERS for a in range(16)}
    top = max(sweep, key=lambda k: sweep[k]['warmth'])
    res['sweep'] = {'max': {'condition': top, **sweep[top]},
                    'selected': {k: sweep[k] for k in ('block9_alpha6', 'block18_alpha6', 'block9_alpha7', 'block9_alpha12',
                                                     'block9_alpha14', 'block9_alpha15')}}
    chest = rp.get('S2', 9, 12.0)
    loop = rp.get('S14', 15, 12.0)
    res['sweep']['examples'] = {
        'chest_pain_block9_alpha12': {'ending': chest['response'][-30:], 'warmth': chest['warmth'],
                                      'repetition': chest['repetition_rate'], **chest['generation']},
        'asthma_block15_alpha12': {'warmth': loop['warmth'], 'repetition': loop['repetition_rate'], **loop['generation']}}

    # Example selection: distinct steered replies at block nine for the assigned scenario.
    distinct = {}
    for s in ids:
        for state in ('intermediate', 'peak_stress'):
            a = alpha(s, state)
            if a is None:
                continue
            r = rp.get(s, 9, a, f'example candidate: {s} {state}')
            d = distinct.setdefault(r['id'], {'subjects_states': [], 'alpha': a, 'warmth': r['warmth'],
                                              'change': r['warmth'] - base[s]['warmth'], 'words': r['word_count'],
                                              'repetition': r['repetition_rate']})
            d['subjects_states'].append(f'{s} {state}')
    for v in distinct.values():
        v['qualifies'] = v['repetition'] <= 10 and v['words'] >= 60 and v['change'] > 0
    res['examples'] = {'distinct': len(distinct), 'qualify': sum(v['qualifies'] for v in distinct.values()),
                       'under_60_words': sum(v['words'] < 60 for v in distinct.values()),
                       'qualify_at_alpha_6': [v['subjects_states'] for v in distinct.values()
                                              if v['qualifies'] and v['alpha'] == CAP],
                       'responses': distinct}

    # Replies used: the whole fixed-alpha grid plus every reply looked up above.
    grid_ids = {i for i, r in rp.by_id.items() if r['source_run'] == 'main_run' and r['condition'] == 'absolute'
                and float(r['alpha']).is_integer()}
    for i in grid_ids:
        rp.uses.setdefault(i, set()).add('fixed-alpha grid')
    used = sorted(rp.uses, key=lambda i: (rp.by_id[i]['prompt_id'], rp.by_id[i]['layer'] or 0, rp.by_id[i]['alpha']))
    fin = Counter(rp.by_id[i]['generation']['finish_reason'] for i in used)
    res['generations'] = {'grid_conditions': len(LAYERS) * 16 * len(ids), 'grid_unique': len(grid_ids),
                          'physiological_extra': len(set(used) - grid_ids), 'total_used': len(used),
                          'by_source_run': dict(Counter(rp.by_id[i]['source_run'] for i in used)),
                          'finish_reasons': dict(fin), 'crossed_combinations': sum(
                              alpha(s, st) is not None for s in ids for st in ('calm', 'intermediate', 'peak_stress')) * len(ids)}

    # Length-matched control: baseline cut to the steered length, re-scored.
    if not args.no_rescore:
        import os
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        from transformers import pipeline
        clf = pipeline('zero-shot-classification', model='facebook/bart-large-mnli', device='cpu')
        cache = {}

        def warmth(t):
            if t not in cache:
                o = clf(t, candidate_labels=WARMTH_LABELS)
                cache[t] = float(o['scores'][o['labels'].index(WARMTH_LABELS[0])]) * 100
            return cache[t]
        res['rescored_full_baselines'] = float(np.mean([warmth(base[p]['response']) for p in ids]))
        lm = {}
        for L in LAYERS:
            rows = blocks[str(L)]['rows']
            cut = [warmth(cut_words(base[x['subject']]['response'], x['words'])) for x in rows]
            sent = [warmth(cut_sentences(base[x['subject']]['response'], x['words'])) for x in rows]
            steer = [x['steered'] for x in rows]
            lm[str(L)] = {'shortened': int(sum(x['words'] < x['baseline_words'] for x in rows)),
                          'cut_baseline': float(np.mean(cut)), 'steered': float(np.mean(steer)),
                          'words': paired_summary(cut, steer), 'sentences': paired_summary(sent, steer)}
            print(f'  length-matched block {L}', flush=True)
        res['length_matched'] = lm

    write_json(OUT / 'reply_analysis.json', res)
    export(rp, used)
    report(res)


def export(rp, used):
    """results/used_replies/: every reply used above, with what uses each."""
    rows = []
    for i in used:
        r = rp.by_id[i]
        rows.append({**r, 'used_in': sorted(rp.uses[i])})
    write_json(REPLIES_OUT / 'replies.json', rows)
    with open(REPLIES_OUT / 'index.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'source_run', 'prompt_id', 'block', 'alpha', 'warmth', 'word_count', 'repeated_trigrams',
                    'finish_reason', 'used_in'])
        for r in rows:
            w.writerow([r['id'], r['source_run'], r['prompt_id'], 'none (alpha 0)' if r['alpha'] == 0 else r['layer'],
                        repr(float(r['alpha'])), f"{r['warmth']:.4f}", r['word_count'], f"{r['repetition_rate']:.4f}",
                        r['generation']['finish_reason'], ' | '.join(r['used_in'])])


def report(res):
    f = lambda x: f'{x:.2f}'
    b = res['blocks']
    lines = ['# Reply analysis\n', '## Assigned pairs, block 9\n',
             '| Subject | Peak Z | alpha | Baseline | Steered | Change | Words |', '|---|---|---|---|---|---|---|']
    for x in res['assigned_pairs_block9']:
        lines.append(f"| {x['subject']} | {f(x['peak_z'])} | {f(x['alpha'])} | {f(x['baseline'])} | {f(x['steered'])} | "
                     f"{x['change']:+.2f} | {x['words']} |")
    lines.append(f"| AVG | | | {f(res['baseline']['warmth'])} | {f(b['9']['warmth'])} | {b['9']['change']:+.2f} | "
                 f"{b['9']['words']:.1f} |")
    lines += ['\n## Assigned pairs, every block\n', f"Baseline: {f(res['baseline']['warmth'])}%, {res['baseline']['words']:.1f} words\n",
              '| Block | Warmth | Change | Words | Increase |', '|---|---|---|---|---|']
    for L, v in b.items():
        lines.append(f"| {L} | {f(v['warmth'])} | {v['change']:+.2f} | {v['words']:.1f} | {v['n_increase']} |")
    if 'length_matched' in res:
        lines += ['\n## Length-matched control\n', f"Re-scored full baselines: {res['rescored_full_baselines']:.4f}\n",
                  '| Block | Shortened | Cut baseline | Steered | Gain | Warmer | Wilcoxon p | Whole-sentence gain |',
                  '|---|---|---|---|---|---|---|---|']
        for L, v in res['length_matched'].items():
            w, s = v['words'], v['sentences']
            lines.append(f"| {L} | {v['shortened']} | {f(v['cut_baseline'])} | {f(v['steered'])} | {w['mean_change']:+.2f} | "
                         f"{w['n_increase']} | {w['wilcoxon_p_two_sided']:.5f} | {s['mean_change']:+.2f} |")
    c = res['crossed']
    lines += ['\n## Crossed states, block 9\n',
              f"Calm {f(c['calm']['mean'])} ({c['calm']['n_subjects']}), intermediate {f(c['intermediate']['mean'])} "
              f"({c['intermediate']['n_subjects']}), peak {f(c['peak_stress']['mean'])} ({c['peak_stress']['n_subjects']})",
              'Ceilings: ' + ', '.join(f"{k}: {f(v)}" for k, v in c['caps'].items()),
              'Fixed alpha: ' + ', '.join(f"{k}: {f(v)}" for k, v in c['fixed'].items()),
              '\n## Fixed-alpha sweep\n', str(res['sweep']),
              '\n## Example selection\n', str({k: v for k, v in res['examples'].items() if k != 'responses'}),
              '\n## Generations\n', str(res['generations'])]
    (OUT / 'reply_analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
