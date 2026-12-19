"""Offline WESAD replay coupled to absolute activation steering."""
import argparse
import json
from pathlib import Path

if __package__:
    from .physiology import (WEIGHTS, FEATURE_ORDER, WINDOW_SIZE, FS, load_subject_windows,
                             calibrate_baseline, calculate_z_stress, z_stress_to_alpha,
                             stress_diagnostics)
    from .runtime import (PROJECT_ROOT, RESULTS_DIR, load_model, load_probe, generate_absolute,
                          fresh_run_dir, run_manifest, sha256_file, write_json)
    from .metrics import measure, WARMTH_LABELS, LEGACY_WARMTH_LABELS
else:
    from physiology import (WEIGHTS, FEATURE_ORDER, WINDOW_SIZE, FS, load_subject_windows,
                            calibrate_baseline, calculate_z_stress, z_stress_to_alpha,
                            stress_diagnostics)
    from runtime import (PROJECT_ROOT, RESULTS_DIR, load_model, load_probe, generate_absolute,
                         fresh_run_dir, run_manifest, sha256_file, write_json)
    from metrics import measure, WARMTH_LABELS, LEGACY_WARMTH_LABELS

ALPHA_MIN, ALPHA_MAX = 0.0, 6.0


def load_empathy_direction(model_name, device=None, results_dir=None, allow_legacy=False):
    directory = Path(results_dir or RESULTS_DIR / "corrected")
    layer, vector, _, _ = load_probe(model_name, directory, allow_legacy)
    return layer, vector


def generate_steered(model, tokenizer, device, empathy_direction, best_layer,
                     prompt, alpha, max_new_tokens=256):
    return generate_absolute(model, tokenizer, empathy_direction, best_layer,
                             prompt, alpha, max_new_tokens)


def prepare_subject(subject, wesad_path, calibration_seconds=300, weights=None, legacy_sampling=False):
    result = load_subject_windows(subject, wesad_path, balance=legacy_sampling)
    if result is None:
        raise FileNotFoundError(f"No WESAD recording for {subject}")
    baseline, stress = result
    if stress.empty:
        raise ValueError(f"No usable stress windows for {subject}")
    duration = 0 if legacy_sampling else calibration_seconds
    means, stds, calibration_ids = calibrate_baseline(baseline, duration)
    windows = []
    for label, frame in (("Baseline", baseline), ("Stress", stress)):
        for _, row in frame.iterrows():
            features = {f: float(row[f]) for f in FEATURE_ORDER}
            total, scores, contributions = calculate_z_stress(features, means, stds, weights)
            windows.append({
                "window_index": int(row.original_window) + 1,
                "original_window": int(row.original_window),
                "start_sample": int(row.start_sample), "end_sample": int(row.end_sample),
                "start_seconds": float(row.start_seconds), "end_seconds": float(row.end_seconds),
                "label": label, "features": features, "z_stress": total,
                "z_scores": scores, "contributions": contributions,
                "alpha": z_stress_to_alpha(total), "in_zone": total > 0,
                "diagnostics": stress_diagnostics(stds, scores),
            })
    calm = [w for w in windows if w["label"] == "Baseline"
            and (not duration or w["original_window"] not in calibration_ids)]
    if not calm:
        raise ValueError("No independent baseline evaluation window remains after calibration.")
    stressed = [w for w in windows if w["label"] == "Stress"]
    chosen = [
        {**min(calm, key=lambda w: w["z_stress"]), "demo_label": "CALMEST BASELINE WINDOW"},
        {**max(stressed, key=lambda w: w["z_stress"]), "demo_label": "HIGHEST STRESS WINDOW"},
    ]
    return {
        "subject": subject, "baseline_means": means, "baseline_stds": stds,
        "calibration_window_ids": calibration_ids, "calibration_seconds": duration,
        "window_seconds": WINDOW_SIZE, "stride_seconds": WINDOW_SIZE,
        "processing": "offline_full_record_zero_phase", "legacy_sampling": legacy_sampling,
        "window_diagnostics": baseline.attrs, "all_windows": windows, "windows": chosen,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--revision")
    parser.add_argument("--subject", default="S2")
    parser.add_argument("--subjects", nargs="+", help="Process a cohort while loading the LLM once.")
    parser.add_argument("--wesad_path", type=Path, default=PROJECT_ROOT / "data/WESAD/WESAD")
    parser.add_argument("--config-results-dir", type=Path)
    parser.add_argument("--allow-legacy", action="store_true", help="Explicitly reproduce old extraction conventions.")
    parser.add_argument("--legacy-sampling", action="store_true", help="Old balanced/all-baseline calibration; not a held-out protocol.")
    parser.add_argument("--legacy-evaluator", action="store_true")
    parser.add_argument("--weights-json", type=Path, help="Signed weights with training_subjects provenance.")
    parser.add_argument("--calibration-seconds", type=int, default=300)
    parser.add_argument("--features-only", action="store_true", help="Run signal processing without loading an LLM.")
    parser.add_argument("--no_bert", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    subjects = args.subjects or [args.subject]
    if len(set(subjects)) != len(subjects):
        parser.error("Subject IDs must be distinct.")
    weights = WEIGHTS
    weight_metadata = {"source": "historical_cohort_fixed", "held_out_validation": False}
    if args.weights_json:
        weight_metadata = json.loads(args.weights_json.read_text(encoding="utf-8"))
        weights = weight_metadata["weights"]
        training = weight_metadata.get("training_subjects")
        if not isinstance(training, list) or not training:
            parser.error("Weights JSON must identify its training_subjects.")
        if set(training) & set(subjects):
            parser.error("Weight-development and evaluation subjects must be disjoint.")
        weight_metadata["sha256"] = sha256_file(args.weights_json)
    out_dir = fresh_run_dir(prefix="cohort")
    (out_dir / "weights_source.json").write_text(json.dumps(weight_metadata, indent=2), encoding="utf-8")
    # Persist all physiological records before downloading any model.
    prepared = []
    for subject in subjects:
        record = prepare_subject(subject, args.wesad_path, args.calibration_seconds,
                                 weights, args.legacy_sampling)
        record["weights"] = weights
        record["weight_provenance"] = weight_metadata
        record["model"] = args.model
        record["source_sha256"] = sha256_file(Path(__file__))
        prepared.append(record)
        write_json(out_dir / f"physiology_{subject}.json", record)
    print(f"Physiological records: {out_dir}")
    if args.features_only:
        return
    configs = args.config_results_dir or (RESULTS_DIR if args.allow_legacy else RESULTS_DIR / "corrected")
    layer, vector, probe_path, config = load_probe(args.model, configs, args.allow_legacy)
    model, tokenizer, device = load_model(args.model, args.device, args.revision or config.get("model_revision"))
    actual_revision = getattr(model.config, "_commit_hash", None)
    if config.get("model_revision") and actual_revision != config["model_revision"]:
        raise ValueError("Model revision differs from the vector extraction revision.")
    classifier = None
    if not args.no_bert:
        from transformers import pipeline
        classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=-1)
    prompts = json.loads((PROJECT_ROOT / "data/cohort_prompts.json").read_text(encoding="utf-8"))
    manifest = run_manifest(model, args.model, probe_path, layer,
                            allow_legacy=args.allow_legacy, legacy_sampling=args.legacy_sampling,
                            alpha_mapping="clip(Z_stress, 0, 6)", weights=weights,
                            labels=LEGACY_WARMTH_LABELS if args.legacy_evaluator else WARMTH_LABELS,
                            max_new_tokens=args.max_new_tokens, do_sample=False,
                            prompts_sha256=sha256_file(PROJECT_ROOT / "data/cohort_prompts.json"),
                            evaluation_status="pending_independent_content_review")
    write_json(out_dir / "manifest.json", manifest)
    for record in prepared:
        subject = record["subject"]
        if subject not in prompts:
            raise ValueError(f"No registered clinical prompt for {subject}")
        prompt = prompts[subject]
        base, base_generation = generate_absolute(model, tokenizer, vector, layer, prompt, 0.0,
                                                  args.max_new_tokens, return_metadata=True)
        baseline = measure(model, tokenizer, base, classifier, args.legacy_evaluator)
        for window in record["windows"]:
            if window["alpha"] == 0:
                response, generation, scores = base, base_generation, baseline
            else:
                response, generation = generate_absolute(model, tokenizer, vector, layer, prompt,
                                                          window["alpha"], args.max_new_tokens,
                                                          return_metadata=True)
                scores = measure(model, tokenizer, response, classifier, args.legacy_evaluator)
            window.update(baseline_response=base, baseline_warmth=baseline["warmth"],
                          baseline_perplexity=baseline["perplexity"], baseline_generation=base_generation,
                          steered_response=response, steered_warmth=scores["warmth"],
                          steered_perplexity=scores["perplexity"], steered_generation=generation,
                          repetition_rate=scores["repetition_rate"], content_review=None)
        record.update(prompt=prompt, run_manifest="manifest.json")
        write_json(out_dir / f"steered_inference_{subject}.json", record)
        print(f"{subject}: wrote baseline/stress responses")
    print(f"Results: {out_dir}")


if __name__ == "__main__":
    main()
