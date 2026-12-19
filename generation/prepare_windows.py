"""Cache WESAD features once using the original balanced/all-resting baseline."""
import argparse
import json
from pathlib import Path

from src.physiology import WEIGHTS
from src.runtime import sha256_file, write_json
from src.stress_steered_inference import prepare_subject

ROOT = Path(__file__).resolve().parent


def select_states(windows):
    resting = [w for w in windows if w['label'] == 'Baseline']
    stressed = [w for w in windows if w['label'] == 'Stress']
    if not resting or not stressed:
        raise ValueError('Both baseline and stress windows are required.')
    middle = [w for w in stressed if 0 < w['z_stress'] < 6]
    return {
        'calm': {**min(resting, key=lambda w: w['z_stress'])},
        'intermediate': ({**min(middle, key=lambda w: (abs(w['z_stress'] - 3), w['original_window']))}
                         if middle else None),
        'peak_stress': {**max(stressed, key=lambda w: w['z_stress'])},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wesad-path', type=Path, required=True,
                        help='Directory containing S2/S2.pkl, S3/S3.pkl, etc.')
    parser.add_argument('--output', type=Path, default=ROOT / 'prepared')
    parser.add_argument('--subjects', nargs='+')
    args = parser.parse_args()
    subjects = args.subjects or list(json.loads((ROOT / 'data/evaluation_prompts.json').read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        target = args.output / f'{subject}.json'
        raw = args.wesad_path / subject / f'{subject}.pkl'
        raw_hash = sha256_file(raw)
        provenance = {
            'raw_sha256': raw_hash,
            'physiology_source_sha256': sha256_file(ROOT / 'src/physiology.py'),
            'preparation_source_sha256': sha256_file(Path(__file__)),
            'subject_preparation_sha256': sha256_file(ROOT / 'src/stress_steered_inference.py'),
            'weights': WEIGHTS,
            'baseline_policy': 'historical_balanced_all_resting_ddof1_seed20240724',
        }
        if target.exists():
            cached = json.loads(target.read_text())
            if cached.get('cache_provenance') != provenance:
                raise ValueError(f'{target}: cache/source mismatch. Use a different output folder.')
            print(f'{subject}: reusing validated cache', flush=True)
            continue
        record = prepare_subject(subject, args.wesad_path, calibration_seconds=0,
                                 weights=WEIGHTS, legacy_sampling=True)
        record['weights'] = WEIGHTS
        record['cache_provenance'] = provenance
        record['selected_states'] = select_states(record['all_windows'])
        record['intermediate_rule'] = 'Stress-label window with 0 < Z < 6 closest to 3; absent if none'
        record['calm_overlaps_baseline_calibration'] = True
        record['weight_provenance'] = 'Existing cohort-derived coefficients; not held-out validation'
        archived = ROOT / 'historical' / f'steered_inference_{subject}.json'
        if archived.exists():
            old = json.loads(archived.read_text())
            old_stress = next(w for w in old['windows'] if w['label'] == 'Stress')
            record['historical_peak_check'] = {
                'archived_z_stress': old_stress['z_stress'],
                'prepared_z_stress': record['selected_states']['peak_stress']['z_stress'],
                'absolute_difference': abs(old_stress['z_stress'] - record['selected_states']['peak_stress']['z_stress']),
            }
        write_json(target.with_suffix('.tmp'), record)
        target.with_suffix('.tmp').replace(target)
        print(f'{subject}: cached {len(record["all_windows"])} windows; '
              f'intermediate={record["selected_states"]["intermediate"] is not None}', flush=True)


if __name__ == '__main__':
    main()
