"""Generate replies at the exact alphas of the floored stress index.

The floored index (each subject's resting SD bounded below by 0.5 x the cohort median
resting SD of that feature) gives six physiological alphas that the original run never
generated. This script generates them with the original code path, model, vectors and
settings of runs/middle_alpha15, so the new replies can replace the nearest-alpha ones.

New generations (108):
  block 9      : 6 alphas x 15 prompts = 90  (Table 1, crossed means, examples, caps)
  blocks 10-18 : S2 prompt at 2.4081 and S8 prompt at 3.4637 = 18  (blocks table,
                 length-matched table)

Before any new generation, it regenerates six replies that already exist in the
original run and requires each to match the saved text exactly. If any differs, it
stops: the new replies would not be comparable with the saved ones on this setup.

Date in the prompt: the Llama 3.2 chat template writes "Today Date: <day Mon year>"
into the system header, from the server's local clock. The original replies carry the
date they were generated on, so every generation here pins that date. By default it
is read from the modification times of the original run's response files (server
local time, the same clock the template uses); --date overrides it, for example
--date "15 Nov 2026".

Run from server_experiments/, on the same kind of GPU server as the original run:

    python rerun_floor_alphas.py --plan-only          # list the jobs, no model
    python -u rerun_floor_alphas.py                   # checks, then 108 generations

Resumable: rerunning the same command skips replies already saved. Output goes to
runs/floor_exact/ (responses/, checks.json, manifest.json). Copy that folder back.
"""
import argparse
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = 'meta-llama/Llama-3.2-3B-Instruct'
LAYERS = list(range(9, 19))
MAX_NEW_TOKENS = 256

# alpha = clamp(Z_stress, 0, 6) under the floored index, full precision
# (analysis/paper_floor/results.json, "states").
NEW_ALPHAS = {
    'S2 intermediate = peak': 2.4081357788186937,
    'S5 intermediate': 5.694441265217655,
    'S7 intermediate': 5.24252904440179,
    'S8 intermediate': 3.1192907576418816,
    'S8 peak': 3.463710939281461,
    'S14 intermediate': 5.797848453662193,
}
# Assigned pairs whose peak alpha changed: needed at every block for the blocks table.
ASSIGNED_ALL_BLOCKS = {'S2': NEW_ALPHAS['S2 intermediate = peak'], 'S8': NEW_ALPHAS['S8 peak']}

# Saved replies regenerated first as a reproduction check: (prompt, block, alpha).
# Block None is the unsteered baseline.
CHECKS = [('S8', None, 0.0), ('S8', 9, 3.7877), ('S2', 9, 2.4059),
          ('S8', 9, 3.1019), ('S5', 9, 6.0), ('S2', 15, 2.4059)]


def plan(prompts):
    from run_experiments import response_key
    jobs = {}

    def add(prompt_id, layer, alpha, why):
        key = response_key(prompt_id, layer, alpha)
        job = jobs.setdefault(key, {'id': key, 'prompt_id': prompt_id, 'prompt': prompts[prompt_id],
                                    'layer': layer, 'alpha': float(alpha), 'condition': 'absolute',
                                    'purpose': []})
        job['purpose'].append(why)

    for name, alpha in NEW_ALPHAS.items():
        for prompt_id in prompts:
            add(prompt_id, 9, alpha, f'block 9 crossing: {name}')
    for prompt_id, alpha in ASSIGNED_ALL_BLOCKS.items():
        for layer in LAYERS[1:]:
            add(prompt_id, layer, alpha, f'assigned pair {prompt_id}, block {layer}')
    return list(jobs.values())


def saved_responses(run_dir):
    combined = run_dir / 'responses.json'
    if combined.exists():
        return json.loads(combined.read_text(encoding='utf-8'))
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted((run_dir / 'responses').glob('*.json'))]


def find_saved(rows, prompt_id, layer, alpha):
    hits = [r for r in rows if r['condition'] == 'absolute' and r['prompt_id'] == prompt_id
            and r['layer'] == layer and abs(r['alpha'] - alpha) < 5e-5]
    if len(hits) != 1:
        raise ValueError(f'Expected one saved reply for {prompt_id}, block {layer}, alpha {alpha}; found {len(hits)}.')
    return hits[0]


def generation_dates(run_dir):
    """Chat-template date of each saved reply, from its file time in server local time."""
    from datetime import datetime as dt
    return {p.stem: dt.fromtimestamp(p.stat().st_mtime).strftime('%d %b %Y')
            for p in (run_dir / 'responses').glob('*.json')}


def pin_date(tokenizer, holder):
    """Make apply_chat_template use holder['date'] as the template's date_string."""
    original = tokenizer.apply_chat_template

    def patched(*args, **kwargs):
        kwargs['date_string'] = holder['date']
        return original(*args, **kwargs)
    tokenizer.apply_chat_template = patched
    probe = patched([{'role': 'system', 'content': 'x'}, {'role': 'user', 'content': 'y'}],
                    tokenize=False, add_generation_prompt=True)
    if f"Today Date: {holder['date']}" not in probe:
        raise RuntimeError('The chat template did not take the pinned date; stopping.')


def load_vectors(run_dir, model, tokenizer, allow_reextract):
    import numpy as np
    from src.runtime import sha256_file, validate_direction
    info = json.loads((run_dir / 'vectors.json').read_text(encoding='utf-8'))
    probes = ROOT / info['relative_directory'] / MODEL.replace('/', '_') / 'probes'
    missing = [l for l in LAYERS if not (probes / f'empathy_direction_layer_{l}.npy').exists()]
    if missing:
        if not allow_reextract:
            raise FileNotFoundError(f'Vector cache {probes} is missing blocks {missing}. Copy the original '
                                    'vectors/ folder here, or pass --allow-reextract (checked by SHA-256).')
        from src.probe_extraction import EmpathyProbeExtractor
        extractor = EmpathyProbeExtractor(MODEL, LAYERS, data_dir=ROOT / 'data', results_dir=ROOT / info['relative_directory'])
        extractor.model, extractor.tokenizer = model, tokenizer
        extractor.train_probes()
    for l in LAYERS:
        if sha256_file(probes / f'empathy_direction_layer_{l}.npy') != info['sha256'][str(l)]:
            raise ValueError(f'Block {l} vector does not match the original run (SHA-256). Stopping.')
    return {l: validate_direction(np.load(probes / f'empathy_direction_layer_{l}.npy'), model.config.hidden_size)
            for l in LAYERS}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source-run', default='runs/middle_alpha15', help='Original run folder (vectors.json, responses).')
    parser.add_argument('--out', default='runs/floor_exact')
    parser.add_argument('--revision', help='Pin the model revision, if the original run did.')
    parser.add_argument('--allow-reextract', action='store_true')
    parser.add_argument('--continue-on-mismatch', action='store_true',
                        help='Generate even if a reproduction check fails (not recommended).')
    parser.add_argument('--date', help='Chat-template date for new replies, e.g. "15 Nov 2026". '
                                           'Default: the date the original replies were generated.')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()

    prompts = json.loads((ROOT / 'data/evaluation_prompts.json').read_text(encoding='utf-8'))
    jobs = plan(prompts)
    print(f'{len(jobs)} new generations (+{len(CHECKS)} reproduction checks).', flush=True)
    from collections import Counter
    source = ROOT / args.source_run
    dates = generation_dates(source)
    counts = Counter(dates.values())
    print(f'Original replies by chat-template date (server local time): {dict(counts)}', flush=True)
    new_date = args.date or (counts.most_common(1)[0][0] if counts else None)
    if new_date is None:
        raise SystemExit(f'No response files under {source / "responses"}; pass --date "DD Mon YYYY".')
    if len(counts) > 1 and not args.date:
        print(f'Note: the original run spans {len(counts)} dates; new replies use the most common, '
              f'{new_date}. Each check uses its own reply\'s date.', flush=True)
    print(f'New replies use: Today Date: {new_date}', flush=True)
    if args.plan_only:
        for job in jobs:
            print(f"  {job['prompt_id']:>4} block {job['layer']:>2} alpha {job['alpha']:.4f}  ({'; '.join(job['purpose'])})")
        return

    import torch
    from run_experiments import atomic_json
    from src.metrics import measure
    from src.runtime import generate_absolute, load_model, sha256_file
    from transformers import pipeline

    out = ROOT / args.out
    (out / 'responses').mkdir(parents=True, exist_ok=True)
    original = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))['settings']

    torch.manual_seed(42)
    model, tokenizer, _ = load_model(MODEL, 'auto', args.revision)
    holder = {'date': new_date}
    pin_date(tokenizer, holder)
    vectors = load_vectors(source, model, tokenizer, args.allow_reextract)
    classifier = pipeline('zero-shot-classification', model='facebook/bart-large-mnli', device='cpu')

    def run(prompt_id, layer, alpha):
        block = LAYERS[0] if layer is None else layer
        text, generation = generate_absolute(model, tokenizer, vectors[block], block, prompts[prompt_id],
                                             alpha, MAX_NEW_TOKENS, return_metadata=True)
        return text, generation, measure(model, tokenizer, text, classifier)

    environment = {'python': platform.python_version(), 'torch': torch.__version__,
                   'cuda_runtime': torch.version.cuda,
                   'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                   'transformers': __import__('transformers').__version__,
                   'dtype': str(next(model.parameters()).dtype),
                   'device_map': {str(k): str(v) for k, v in getattr(model, 'hf_device_map', {}).items()},
                   'attention_implementation': getattr(model.config, '_attn_implementation', None),
                   'model_revision': getattr(model.config, '_commit_hash', None)}
    atomic_json(out / 'manifest.json', {
        'created_at': datetime.now(timezone.utc).isoformat(), 'source_run': args.source_run,
        'source_signature_settings': {k: original.get(k) for k in ('model', 'dtype', 'max_new_tokens', 'do_sample',
                                                                     'steering', 'activation', 'system_prompt',
                                                                     'attention_implementation', 'environment')},
        'environment': environment, 'new_alphas': NEW_ALPHAS, 'job_count': len(jobs),
        'chat_template_date': new_date, 'original_dates': dict(counts),
        'script_sha256': sha256_file(Path(__file__))})

    checks_path = out / 'checks.json'
    previous = json.loads(checks_path.read_text()) if checks_path.exists() else []
    if previous and all(c['identical'] and c.get('chat_template_date') == new_date for c in previous):
        print('Reproduction checks already passed; skipping.', flush=True)
    else:
        rows, checks = saved_responses(source), []
        for prompt_id, layer, approx in CHECKS:
            saved = find_saved(rows, prompt_id, layer, approx)
            holder['date'] = dates.get(saved['id'], new_date)
            text, generation, scores = run(prompt_id, layer, saved['alpha'])
            holder['date'] = new_date
            same = text == saved['response']
            first_diff = None if same else next((i for i, (a, b) in enumerate(zip(text, saved['response'])) if a != b),
                                                 min(len(text), len(saved['response'])))
            checks.append({'prompt_id': prompt_id, 'layer': layer, 'alpha': saved['alpha'], 'identical': same,
                           'chat_template_date': new_date, 'check_date': dates.get(saved['id'], new_date),
                           'first_differing_character': first_diff,
                           'saved_words': saved['word_count'], 'new_words': generation['word_count'],
                           'saved_warmth': saved['warmth'], 'new_warmth': scores['warmth'],
                           'new_response': None if same else text})
            print(f"check {prompt_id} block {layer} alpha {saved['alpha']:.4f} "
                  f"(date {dates.get(saved['id'], new_date)}): "
                  f"{'IDENTICAL' if same else f'DIFFERENT from character {first_diff}'}", flush=True)
        atomic_json(checks_path, checks)
        if not all(c['identical'] for c in checks) and not args.continue_on_mismatch:
            raise SystemExit('Reproduction check failed: this setup does not reproduce the saved replies. '
                             'No new replies were generated. Send back runs/floor_exact/checks.json.')

    todo = [j for j in jobs if not (out / 'responses' / f"{j['id']}.json").exists()]
    print(f'{len(jobs) - len(todo)} saved, {len(todo)} remaining.', flush=True)
    for index, job in enumerate(todo, 1):
        text, generation, scores = run(job['prompt_id'], job['layer'], job['alpha'])
        atomic_json(out / 'responses' / f"{job['id']}.json",
                    {**{k: v for k, v in job.items() if k != 'purpose'}, 'purpose': job['purpose'],
                     'chat_template_date': new_date, 'response': text, 'generation': generation, **scores})
        print(f"{index}/{len(todo)} {job['prompt_id']} block={job['layer']} alpha={job['alpha']:.4f} "
              f"warmth={scores['warmth']:.2f} words={scores['word_count']}", flush=True)
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
