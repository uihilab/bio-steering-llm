"""Stress-index results.

Weights and floors, raised standard deviations, the Z_stress distribution, per-subject AUC, the
selected calm / intermediate / peak states, the resting windows outside the balanced
set, and the stability of the peak index over 2,000 redraws of the resting windows.

    python analysis/stress_index.py   ->  results/analysis/stress_index.json, stress_index.md
"""
import numpy as np

from common import (CAP, FEATURES, OUT, W, auc, clamp, feature_matrix, fit_index, load_windows, sid_key,
                    stress_index, write_json, z_stress)

DRAWS, SEED = 2000, 20261215


def main():
    ids, subj, floor = stress_index()
    windows = load_windows()
    res = {'weights': dict(zip(FEATURES, W.tolist())), 'floor': dict(zip(FEATURES, floor.tolist()))}

    raised = [{'subject': s, 'feature': f, 'own_sd': float(o), 'floor': float(fl)}
              for s in ids for f, o, fl in zip(FEATURES, subj[s]['resting_sd'], floor) if o < fl]
    res['raised_sds'] = {'n': len(raised), 'of': len(ids) * len(FEATURES),
                         'per_feature': {f: sum(r['feature'] == f for r in raised) for f in FEATURES},
                         'list': raised}
    j = FEATURES.index('eda_tonic')
    med = float(np.median([subj[s]['resting_sd'][j] for s in ids]))
    res['s16_tonic_eda'] = {'own_sd': float(subj['S16']['resting_sd'][j]), 'cohort_median_sd': med,
                            'median_over_own': med / float(subj['S16']['resting_sd'][j])}

    dist = {}
    for lab, key in (('Baseline', 'rest'), ('Stress', 'stress')):
        z = np.array([r['z'] for s in ids for r in subj[s]['rows'] if r['label'] == lab])
        dist[key] = {'windows': int(len(z)), 'min': float(z.min()), 'median': float(np.median(z)),
                     'p95': float(np.percentile(z, 95)), 'max': float(z.max()), 'above_6': int((z > 6).sum())}
    res['distribution'] = dist
    per_auc = {s: auc([r['z'] for r in subj[s]['rows'] if r['label'] == 'Stress'],
                      [r['z'] for r in subj[s]['rows'] if r['label'] == 'Baseline']) for s in ids}
    res['auc'] = {'mean': float(np.mean(list(per_auc.values()))), 'min': min(per_auc.values()),
                  'min_subject': min(per_auc, key=per_auc.get), 'per_subject': per_auc}
    res['states'] = {s: subj[s]['states'] for s in ids}
    st = res['states']
    res['state_counts'] = {k: sum(st[s][k] is not None for s in ids) for k in ('calm', 'intermediate', 'peak_stress')}
    res['peaks_below_6'] = [s for s in ids if st[s]['peak_stress']['z_stress'] < CAP]
    res['peaks_at_cap'] = sum(st[s]['peak_stress']['alpha'] >= CAP for s in ids)

    # Resting windows outside the balanced set, scored with each subject's balanced-set parameters.
    unseen = []
    for s in ids:
        X = feature_matrix([w for w in windows[s] if w['label'] == 'Baseline' and not w['balanced']])
        unseen += list(z_stress(X, subj[s]['mean'], subj[s]['scale']))
    unseen = np.array(unseen)
    res['unseen_rest'] = {'n': int(len(unseen)), 'max_z': float(unseen.max()),
                          'alpha_ge_1': int((unseen >= 1).sum()), 'alpha_ge_3': int((unseen >= 3).sum())}

    # Stability: redraw each subject's balanced resting windows from all its resting windows.
    R_all = {s: feature_matrix([w for w in windows[s] if w['label'] == 'Baseline']) for s in ids}
    S_all = {s: feature_matrix([w for w in windows[s] if w['label'] == 'Stress']) for s in ids}
    k = {s: len(S_all[s]) for s in ids}
    rng = np.random.default_rng(SEED)
    peak = {s: np.empty(DRAWS) for s in ids}
    for b in range(DRAWS):
        pick = {s: np.sort(rng.choice(len(R_all[s]), k[s], replace=False)) for s in ids}
        params, _, _ = fit_index({s: R_all[s][pick[s]] for s in ids})
        for s in ids:
            peak[s][b] = z_stress(S_all[s], *params[s]).max()
    per = {}
    for s in ids:
        lo, mid, hi = np.percentile(peak[s], [5, 50, 95])
        per[s] = {'p5': float(lo), 'median': float(mid), 'p95': float(hi),
                  'share_draws_peak_below_cap': float(np.mean(peak[s] < CAP))}
    res['stability'] = {
        'draws': DRAWS, 'seed': SEED,
        'resting_windows_available': {s: len(R_all[s]) for s in ids}, 'resting_windows_used': k,
        'max_p95_peak': max(v['p95'] for v in per.values()),
        'max_p95_subject': max(per, key=lambda s: per[s]['p95']),
        'always_capped': [s for s in ids if per[s]['share_draws_peak_below_cap'] == 0],
        'peak_alpha_varies': [s for s in ids if per[s]['share_draws_peak_below_cap'] > 0],
        'per_subject': per}
    write_json(OUT / 'stress_index.json', res)

    f = lambda x: f'{x:.4f}'
    lines = ['# Stress index\n', '| Feature | Weight | Floor |', '|---|---|---|']
    lines += [f'| {k} | {res["weights"][k]:+.4f} | {res["floor"][k]:.4g} |' for k in FEATURES]
    lines += ['', f'Raised SDs: {len(raised)} of {len(ids) * len(FEATURES)}; per feature {res["raised_sds"]["per_feature"]}',
              f'S16 tonic EDA SD {f(res["s16_tonic_eda"]["own_sd"])} (cohort median / own = '
              f'{res["s16_tonic_eda"]["median_over_own"]:.1f})', '',
              '| State | Windows | Min | Median | 95th pct. | Max | Above 6 |', '|---|---|---|---|---|---|---|']
    for key in ('rest', 'stress'):
        d = dist[key]
        lines.append(f'| {key} | {d["windows"]} | {d["min"]:.2f} | {d["median"]:.2f} | {d["p95"]:.2f} | '
                     f'{d["max"]:.2f} | {d["above_6"]} |')
    lines += ['', f'AUC mean {res["auc"]["mean"]:.3f}, lowest {res["auc"]["min"]:.3f} ({res["auc"]["min_subject"]})', '',
              '| Subject | Calm alpha | Intermediate alpha | Peak Z | Peak alpha |', '|---|---|---|---|---|']
    for s in ids:
        i = st[s]['intermediate']
        lines.append(f'| {s} | {st[s]["calm"]["alpha"]:.2f} | {"-" if i is None else f(i["alpha"])} | '
                     f'{st[s]["peak_stress"]["z_stress"]:.4f} | {f(st[s]["peak_stress"]["alpha"])} |')
    u, sb = res['unseen_rest'], res['stability']
    lines += ['', f'States: {res["state_counts"]}', f'Unseen resting windows: {u}',
              f'Redraws: largest 95th-percentile peak {sb["max_p95_peak"]:.1f} ({sb["max_p95_subject"]}); '
              f'always capped {len(sb["always_capped"])}; peak alpha varies for {", ".join(sb["peak_alpha_varies"])}']
    (OUT / 'stress_index.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
