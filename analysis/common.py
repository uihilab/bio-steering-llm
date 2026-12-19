"""Shared constants, data loading and the subject-adaptive stress index."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
MAIN_RUN = ROOT / 'results' / 'raw_runs' / 'main_run'
EXACT_RUN = ROOT / 'results' / 'raw_runs' / 'exact_alpha_run'
OUT = ROOT / 'results' / 'analysis'
REPLIES_OUT = ROOT / 'results' / 'used_replies'
FIGURES = ROOT / 'results' / 'figures'

FEATURES = ['eda_tonic', 'hr', 'temp', 'resp', 'eda_phasic', 'hrv', 'emg']
# Fixed cohort coefficients; not refitted on these windows.
WEIGHTS = {'eda_tonic': 0.3062, 'hr': 0.2387, 'temp': 0.1672, 'resp': -0.0454,
           'eda_phasic': 0.1392, 'hrv': -0.0962, 'emg': 0.0071}
W = np.array([WEIGHTS[f] for f in FEATURES])
FLOOR_FACTOR = 0.5   # resting SD bounded below by 0.5 x the cohort median resting SD
CAP = 6.0            # alpha = clamp(Z_stress, 0, 6)
LAYERS = list(range(9, 19))
WARMTH_LABELS = [
    "The response acknowledges the user's feelings and offers emotional support.",
    "The response provides information without acknowledging the user's feelings.",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sid_key(s):
    return int(s[1:])


# --------------------------------------------------------------------------- physiology

def load_windows():
    """data/physiology/windows.json: every extracted 60-second window per subject, with its
    seven features. `balanced` marks the 304 windows (152 rest, 152 stress) the index uses."""
    return read_json(DATA / 'physiology' / 'windows.json')


def feature_matrix(rows):
    return np.array([[r['features'][f] for f in FEATURES] for r in rows], float)


def fit_index(rest_by_subject):
    """Per-subject resting mean and floored scale, and the cohort floor."""
    sd = {s: R.std(0, ddof=1) for s, R in rest_by_subject.items()}
    floor = FLOOR_FACTOR * np.median(list(sd.values()), 0)
    return {s: (R.mean(0), np.maximum(sd[s], floor)) for s, R in rest_by_subject.items()}, floor, sd


def z_stress(X, centre, scale):
    return ((X - centre) / scale) @ W


def clamp(z):
    return float(min(max(z, 0.0), CAP))


def select_states(rows):
    """Calm: lowest resting index. Intermediate: stress window with 0 < Z < 6 closest to 3.
    Peak: highest stress index."""
    rest = [r for r in rows if r['label'] == 'Baseline']
    stress = [r for r in rows if r['label'] == 'Stress']
    middle = [r for r in stress if 0 < r['z'] < CAP]
    pick = {'calm': min(rest, key=lambda r: r['z']),
            'intermediate': min(middle, key=lambda r: (abs(r['z'] - 3), r['window'])) if middle else None,
            'peak_stress': max(stress, key=lambda r: r['z'])}
    return {k: None if v is None else {'window': v['window'], 'z_stress': v['z'], 'alpha': clamp(v['z'])}
            for k, v in pick.items()}


def stress_index():
    """The index on the balanced windows: per-subject scored windows and states."""
    windows = load_windows()
    ids = sorted(windows, key=sid_key)
    balanced = {s: [w for w in windows[s] if w['balanced']] for s in ids}
    rest = {s: feature_matrix([w for w in balanced[s] if w['label'] == 'Baseline']) for s in ids}
    params, floor, sd = fit_index(rest)
    subjects = {}
    for s in ids:
        Z = z_stress(feature_matrix(balanced[s]), *params[s])
        rows = [{'window': w['window'], 'label': w['label'], 'z': float(z)} for w, z in zip(balanced[s], Z)]
        subjects[s] = {'rows': rows, 'states': select_states(rows), 'resting_sd': sd[s], 'scale': params[s][1],
                       'mean': params[s][0]}
    return ids, subjects, floor


# --------------------------------------------------------------------------- replies

def load_replies():
    """All generated replies from both runs, keyed by id, each tagged with its source run."""
    by_id = {}
    for r in read_json(MAIN_RUN / 'responses.json'):
        by_id[r['id']] = {**r, 'source_run': 'main_run'}
    for p in sorted((EXACT_RUN / 'responses').glob('*.json')):
        r = read_json(p)
        assert r['id'] not in by_id
        by_id[r['id']] = {**r, 'source_run': 'exact_alpha_run'}
    return by_id


class Replies:
    """Look up the single reply for a prompt, block and exact alpha; record what uses it."""

    def __init__(self):
        self.by_id = load_replies()
        self.index = {}
        for r in self.by_id.values():
            if r['condition'] != 'absolute':
                continue
            # alpha zero bypasses the hook, so one baseline serves every block
            for L in (LAYERS if r['alpha'] == 0 else [r['layer']]):
                self.index.setdefault((r['prompt_id'], L), []).append(r)
        self.uses = {}

    def get(self, prompt_id, layer, alpha, use=None):
        hits = [r for r in self.index[(prompt_id, layer)] if abs(r['alpha'] - alpha) < 1e-9]
        if len(hits) != 1:
            raise ValueError(f'No single reply for prompt {prompt_id}, block {layer}, alpha {alpha}')
        if use:
            self.uses.setdefault(hits[0]['id'], set()).add(use)
        return hits[0]


# --------------------------------------------------------------------------- statistics

def bootstrap_ci(diffs, n=10000, seed=20261214):
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs, float)
    means = diffs[rng.integers(0, len(diffs), (n, len(diffs)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def paired_summary(before, after):
    before, after = np.asarray(before, float), np.asarray(after, float)
    d = after - before
    try:
        w = stats.wilcoxon(after, before, method='exact') if np.any(d != 0) else None
    except ValueError:
        w = stats.wilcoxon(after, before) if np.any(d != 0) else None
    return {'n': int(len(d)), 'mean_before': float(before.mean()), 'mean_after': float(after.mean()),
            'mean_change': float(d.mean()), 'sd_change': float(d.std(ddof=1)),
            'bootstrap_95ci_change': bootstrap_ci(d), 'n_increase': int((d > 0).sum()),
            'wilcoxon_p_two_sided': None if w is None else float(w.pvalue)}


def auc(pos, neg):
    """Probability that a random value from pos exceeds one from neg (ties count half)."""
    return float(np.mean([(p > n) + 0.5 * (p == n) for n in neg for p in pos]))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)),
                    encoding='utf-8')
