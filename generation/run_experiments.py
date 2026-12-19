"""Resumable absolute-steering grid and crossed cached-physiology replay."""
import argparse
import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.metrics import WARMTH_LABELS, LEGACY_WARMTH_LABELS, measure
from src.physiology import WEIGHTS, calculate_z_stress, z_stress_to_alpha
from src.probe_extraction import EmpathyProbeExtractor
from src.runtime import (generate_absolute, get_decoder_layers, load_model, sha256_file,
                         validate_direction, write_json, SYSTEM_PROMPT)

ROOT = Path(__file__).resolve().parent
MODEL = 'meta-llama/Llama-3.2-3B-Instruct'
SUPPORTIVE_PROMPT = ('You are a helpful medical assistant. Acknowledge the user\'s feelings '
                    'and respond supportively while preserving accurate, actionable guidance. '
                    'Do not replace relevant instructions with reassurance.')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    write_json(temporary, value)
    temporary.replace(path)


def middle_layers(count):
    # Central third, including fractional boundaries: 9..18 for 28 blocks.
    return list(range(count // 3, math.ceil(2 * count / 3)))


def response_key(prompt_id, layer, alpha, condition='absolute'):
    if alpha == 0 and condition == 'absolute':
        layer = None  # The unhooked baseline is independent of decoder block.
    return digest([prompt_id, layer, float(alpha), condition])[:24]


def make_jobs(prompts, layers, alphas, subjects=None, controls=False):
    jobs, links = {}, []

    def add(prompt_id, layer, alpha, condition='absolute'):
        key = response_key(prompt_id, layer, alpha, condition)
        jobs.setdefault(key, {'id': key, 'prompt_id': prompt_id, 'prompt': prompts[prompt_id],
                              'layer': None if alpha == 0 and condition == 'absolute' else layer,
                              'alpha': float(alpha), 'condition': condition})
        return key

    for prompt_id in prompts:
        add(prompt_id, layers[0], 0)
        for layer in layers:
            for alpha in alphas:
                add(prompt_id, layer, alpha)
                if controls and alpha != 0:
                    add(prompt_id, layer, alpha, 'random_direction')
                    add(prompt_id, layer, alpha, 'prompting_plus_steering')
            if controls:
                # Alpha zero with prompting also does not depend on layer.
                add(prompt_id, None, 0, 'prompting_only')
    for subject in subjects or []:
        for state, window in subject['selected_states'].items():
            if window is None:
                links.append({'subject': subject['subject'], 'state': state, 'available': False})
                continue
            for prompt_id in prompts:
                for layer in layers:
                    response_id = add(prompt_id, layer, window['alpha'])
                    links.append({'subject': subject['subject'], 'state': state, 'available': True,
                                  'prompt_id': prompt_id, 'layer': layer, 'alpha': window['alpha'],
                                  'z_stress': window['z_stress'],
                                  'original_window': window['original_window'],
                                  'start_seconds': window['start_seconds'], 'end_seconds': window['end_seconds'],
                                  'response_id': response_id,
                                  'baseline_id': response_key(prompt_id, layer, 0),
                                  'fixed_alpha_control_ids': {str(a): response_key(prompt_id, layer, a) for a in alphas}})
    return list(jobs.values()), links


def load_subjects(directory):
    subjects = []
    for path in sorted(Path(directory).glob('S*.json')):
        subject = json.loads(path.read_text())
        if subject['weights'] != WEIGHTS:
            raise ValueError(f'{path}: weights differ from the packaged original coefficients.')
        for window in subject['all_windows']:
            total, _, _ = calculate_z_stress(window['features'], subject['baseline_means'],
                                              subject['baseline_stds'], WEIGHTS)
            if not math.isclose(total, window['z_stress'], rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(f'{path}: cached stress calculation is inconsistent.')
            if not math.isclose(z_stress_to_alpha(total), window['alpha'], abs_tol=1e-9):
                raise ValueError(f'{path}: cached alpha calculation is inconsistent.')
        from prepare_windows import select_states
        if subject['selected_states'] != select_states(subject['all_windows']):
            raise ValueError(f'{path}: cached state selection is inconsistent.')
        subjects.append(subject)
    expected = set(json.loads((ROOT / 'data/evaluation_prompts.json').read_text()))
    if {s['subject'] for s in subjects} != expected:
        raise ValueError('Expected physiology caches for all 15 subjects. Run prepare_windows.py first.')
    return subjects


def read_prompts(phase):
    data = {p: json.loads((ROOT / f'data/{p}_prompts.json').read_text())
            for p in ('development', 'evaluation')}
    for prompts in data.values():
        if not prompts or any(not isinstance(s, str) or not s.strip() for s in prompts.values()):
            raise ValueError('Prompt files must be nonempty ID-to-text mappings.')
        if len(set(prompts.values())) != len(prompts):
            raise ValueError('Duplicate prompt text.')
    if set(data['development'].values()) & set(data['evaluation'].values()):
        raise ValueError('Development and evaluation prompt texts overlap.')
    return data[phase]


def ensure_manifest(path, expected):
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['experiment_signature'] != expected['experiment_signature']:
            raise ValueError('Run settings, code, or inputs changed. Choose a new --run name.')
    else:
        atomic_json(path, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['development', 'evaluation'], default='development')
    parser.add_argument('--run', required=True, help='Output directory name; same name resumes the exact experiment.')
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--revision')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--layers', type=int, nargs='+', help='Default: central third, zero-based block indices.')
    parser.add_argument('--alphas', type=float, nargs='+', default=list(range(16)))
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--classifier-device', default='cpu')
    parser.add_argument('--legacy-evaluator', action='store_true')
    parser.add_argument('--no-physiology', action='store_true')
    parser.add_argument('--controls', action='store_true', help='Also run random-vector and supportive-prompt controls.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--plan-only', action='store_true', help='Print condition counts without loading any model.')
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in ('.', '..'):
        parser.error('--run must be a single directory name.')
    if (not args.alphas or len(set(args.alphas)) != len(args.alphas)
            or 0 not in args.alphas or any(not math.isfinite(a) or a < 0 for a in args.alphas)):
        parser.error('Alphas must be distinct finite nonnegative values including zero.')
    if args.max_new_tokens <= 0:
        parser.error('--max-new-tokens must be positive.')
    prompts = read_prompts(args.phase)
    cache = ROOT / 'prepared'
    subjects = load_subjects(cache) if args.phase == 'evaluation' and not args.no_physiology else []
    if args.plan_only:
        if args.model != MODEL and not args.layers:
            parser.error('For another model, specify --layers for an offline plan.')
        layers = args.layers or middle_layers(28)
    else:
        torch.manual_seed(args.seed)
        model, tokenizer, _ = load_model(args.model, args.device, args.revision)
        layers = args.layers or middle_layers(len(get_decoder_layers(model)))
    if not layers or len(set(layers)) != len(layers) or any(l < 0 for l in layers):
        parser.error('Layers must be distinct nonnegative block indices.')
    jobs, links = make_jobs(prompts, layers, args.alphas, subjects, args.controls)
    grid_count = len(prompts) * len(layers) * len(args.alphas)
    print(f'Layers={layers}; alphas={args.alphas}; grid rows={grid_count}; '
          f'unique generations including physiology/controls={len(jobs)}', flush=True)
    if args.plan_only:
        return
    from src.runtime import validate_layer
    for layer in layers:
        validate_layer(model, layer)
    source_hashes = {str(p.relative_to(ROOT)).replace('\\', '/'): sha256_file(p)
                     for p in [Path(__file__), ROOT / 'prepare_windows.py', *sorted((ROOT / 'src').glob('*.py'))]}
    signature_inputs = {
        'model': args.model, 'model_revision': getattr(model.config, '_commit_hash', None),
        'tokenizer_revision': getattr(tokenizer, 'init_kwargs', {}).get('_commit_hash'),
        'dtype': str(next(model.parameters()).dtype), 'phase': args.phase,
        'device_request': args.device,
        'device_map': {str(k): str(v) for k, v in getattr(model, 'hf_device_map', {}).items()},
        'attention_implementation': getattr(model.config, '_attn_implementation', None),
        'layers': layers, 'alphas': args.alphas, 'max_new_tokens': args.max_new_tokens,
        'do_sample': False, 'steering': 'h + alpha * unit_vector', 'activation': 'same_block_output',
        'system_prompt': SYSTEM_PROMPT, 'prompts': prompts, 'controls': args.controls,
        'seed': args.seed, 'classifier': 'facebook/bart-large-mnli',
        'labels': LEGACY_WARMTH_LABELS if args.legacy_evaluator else WARMTH_LABELS,
        'training_sha256': sha256_file(ROOT / 'data/contrastive_pairs/train_pairs.jsonl'),
        'test_sha256': sha256_file(ROOT / 'data/contrastive_pairs/test_pairs.jsonl'),
        'sources': source_hashes,
        'physiology': {s['subject']: sha256_file(cache / f'{s["subject"]}.json') for s in subjects},
        'environment': {'python': platform.python_version(), 'torch': torch.__version__,
                        'cuda_runtime': torch.version.cuda,
                        'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                        'numpy': np.__version__,
                        'transformers': __import__('transformers').__version__},
    }
    output = ROOT / 'runs' / args.run
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(),
                'experiment_signature': digest(signature_inputs), 'settings': signature_inputs,
                'grid_rows': grid_count, 'unique_generation_count': len(jobs),
                'note': 'Exploratory response audit; no automatic clinical or optimal-alpha claim.'}
    ensure_manifest(output / 'manifest.json', manifest)
    atomic_json(output / 'jobs.json', jobs)
    atomic_json(output / 'physiology_links.json', links)
    # Vectors are regenerated once for this corrected convention, then cached and
    # reused across phases/runs with the same model, revision, layers and pairs.
    vector_settings = {k: signature_inputs[k] for k in
                       ('model', 'model_revision', 'dtype', 'layers', 'training_sha256', 'test_sha256')}
    vector_settings['sources'] = {k: v for k, v in source_hashes.items()
                                  if k in ('src/runtime.py', 'src/probe_extraction.py')}
    vector_dir = ROOT / 'vectors' / digest(vector_settings)[:20]
    metadata_path = vector_dir / 'extraction.json'
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata['settings'] != vector_settings:
            raise ValueError('Vector cache metadata mismatch.')
        probes_dir = vector_dir / args.model.replace('/', '_') / 'probes'
        for layer in layers:
            if sha256_file(probes_dir / f'empathy_direction_layer_{layer}.npy') != metadata['sha256'][str(layer)]:
                raise ValueError('Vector checksum mismatch.')
    else:
        extractor = EmpathyProbeExtractor(args.model, layers, data_dir=ROOT / 'data', results_dir=vector_dir)
        extractor.model, extractor.tokenizer = model, tokenizer
        extractor.train_probes()
        accuracy = extractor.evaluate_probes({l: np.load(extractor.probes_dir / f'empathy_direction_layer_{l}.npy') for l in layers})
        probes_dir = extractor.probes_dir
        metadata = {'settings': vector_settings, 'training': extractor.training_metadata,
                    'pair_ordering_accuracy': accuracy,
                    'sha256': {str(l): sha256_file(probes_dir / f'empathy_direction_layer_{l}.npy') for l in layers}}
        atomic_json(metadata_path, metadata)
    atomic_json(output / 'vectors.json', {'relative_directory': str(vector_dir.relative_to(ROOT)), **metadata})
    vectors = {l: validate_direction(np.load(probes_dir / f'empathy_direction_layer_{l}.npy'), model.config.hidden_size) for l in layers}
    random_vectors = {}
    for layer in layers:
        vector = torch.randn(model.config.hidden_size, generator=torch.Generator().manual_seed(args.seed + layer))
        random_vectors[layer] = vector / vector.norm()
    response_dir = output / 'responses'
    response_dir.mkdir(exist_ok=True)
    todo = []
    for job in jobs:
        saved = response_dir / f'{job["id"]}.json'
        if saved.exists():
            row = json.loads(saved.read_text())
            if any(row.get(k) != v for k, v in job.items()) or 'generation' not in row or 'warmth' not in row:
                raise ValueError(f'{saved}: incomplete or mismatched response.')
        else:
            todo.append(job)
    print(f'Resuming: {len(jobs) - len(todo)} saved, {len(todo)} remaining.', flush=True)
    if todo:
        from transformers import pipeline
        classifier = pipeline('zero-shot-classification', model='facebook/bart-large-mnli', device=args.classifier_device)
        classifier_revision = getattr(classifier.model.config, '_commit_hash', None)
        evaluator_path = output / 'evaluator.json'
        evaluator_info = {'model': 'facebook/bart-large-mnli', 'revision': classifier_revision,
                          'labels': signature_inputs['labels']}
        if evaluator_path.exists() and json.loads(evaluator_path.read_text()) != evaluator_info:
            raise ValueError('Evaluator revision changed. Start a new run.')
        atomic_json(evaluator_path, evaluator_info)
        for index, job in enumerate(todo, 1):
            layer = layers[0] if job['layer'] is None else job['layer']
            direction = random_vectors[layer] if job['condition'] == 'random_direction' else vectors[layer]
            system = SUPPORTIVE_PROMPT if job['condition'].startswith('prompting') else SYSTEM_PROMPT
            text, generation = generate_absolute(model, tokenizer, direction, layer, job['prompt'],
                                                  job['alpha'], args.max_new_tokens, system_prompt=system,
                                                  return_metadata=True)
            scores = measure(model, tokenizer, text, classifier, args.legacy_evaluator)
            atomic_json(response_dir / f'{job["id"]}.json', {**job, 'response': text, 'generation': generation, **scores})
            print(f'{index}/{len(todo)} {job["prompt_id"]} block={job["layer"]} '
                  f'alpha={job["alpha"]:g} warmth={scores["warmth"]:.2f}', flush=True)
    from report_results import report
    report(output)
    print(f'Completed: {output}', flush=True)


if __name__ == '__main__':
    main()
