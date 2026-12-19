"""Build data/physiology/windows.json, the input of the stress index, from the WESAD recordings.

Extracts the seven features of every 60-second window that lies entirely in the baseline or
stress condition. `balanced` marks the windows the stress index uses: as many resting as stress
windows per subject, drawn with the fixed seed in src/physiology.py. Subjects are processed one
at a time (about 1 GB of memory each). CPU only; needs numpy, scipy and pandas.

    python generation/export_windows.py --wesad-path /path/to/WESAD
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.physiology import FEATURE_ORDER, RNG_SEED, load_subject_windows

ROOT = Path(__file__).resolve().parent


def subject_windows(subject, wesad_path):
    frames = load_subject_windows(subject, str(wesad_path), balance=False)
    if frames is None:
        raise FileNotFoundError(f'No WESAD recording for {subject} in {wesad_path}')
    n = min(len(f) for f in frames)
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for label, frame in zip(('Baseline', 'Stress'), frames):
        # Same draw as load_subject_windows(balance=True).
        keep = set(range(len(frame))) if len(frame) <= n else set(rng.choice(len(frame), n, replace=False).tolist())
        for i, (_, row) in enumerate(frame.iterrows()):
            rows.append({'window': int(row.original_window), 'label': label, 'balanced': i in keep,
                         'features': {f: float(row[f]) for f in FEATURE_ORDER}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--wesad-path', type=Path, required=True,
                        help='Directory containing S2/S2.pkl, S3/S3.pkl, etc.')
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'data' / 'physiology' / 'windows.json')
    args = parser.parse_args()
    subjects = list(json.loads((ROOT / 'data/evaluation_prompts.json').read_text(encoding='utf-8')))
    windows = {}
    for subject in subjects:
        windows[subject] = subject_windows(subject, args.wesad_path)
        print(f'{subject}: {len(windows[subject])} windows', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(windows, indent=1), encoding='utf-8')
    print(f'Written: {args.output}')


if __name__ == '__main__':
    main()
