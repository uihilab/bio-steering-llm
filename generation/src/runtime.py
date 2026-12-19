"""Shared absolute activation steering for the paper experiments.

Block indices are zero based; vectors are extracted from and injected into the
same block output. Alpha is an absolute displacement, not a fraction of ||h||.
"""

import hashlib
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
SYSTEM_PROMPT = "You are a helpful medical assistant."
SCHEMA_VERSION = 2
LAYER_INDEXING = "zero_based_decoder_block"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_device(device="auto"):
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    return device


def get_decoder_layers(model):
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("Expected a Llama/Qwen-style model.model.layers decoder.")
    return layers


def validate_layer(model, layer):
    if isinstance(layer, bool) or not isinstance(layer, int):
        raise ValueError("Layer must be a zero-based integer block index.")
    if not 0 <= layer < len(get_decoder_layers(model)):
        raise ValueError(f"Decoder block {layer} is out of range.")


def input_device(model):
    embedding = model.get_input_embeddings()
    device = embedding.weight.device
    if device.type == "meta":
        execution_device = getattr(getattr(embedding, "_hf_hook", None), "execution_device", None)
        if execution_device is None:
            raise ValueError("Cannot determine the offloaded embedding execution device.")
        device = torch.device(execution_device)
    return device


def load_model(model_name, device="auto", revision=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    selected = resolve_device(device)
    dtype = torch.float32
    if selected.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    placement = "auto" if str(device) == "auto" and selected.type == "cuda" else {"": str(selected)}
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    if not tokenizer.chat_template:
        raise ValueError("This experiment requires a model-native chat template.")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, device_map=placement, torch_dtype=dtype,
    )
    model.eval()
    return model, tokenizer, input_device(model)


def validate_direction(direction, width=None):
    vector = torch.as_tensor(direction).detach().float()
    if vector.ndim != 1 or not torch.isfinite(vector).all():
        raise ValueError("Steering direction must be a finite one-dimensional vector.")
    if width is not None and vector.numel() != width:
        raise ValueError(f"Vector width {vector.numel()} does not match model width {width}.")
    norm = vector.norm().item()
    if not math.isfinite(norm) or not math.isclose(norm, 1.0, rel_tol=1e-3, abs_tol=1e-4):
        raise ValueError("Steering direction must have unit norm; regenerate invalid vectors.")
    return vector


def capture_block_outputs(model, inputs, layers):
    """Capture last-token block outputs in one pass, with exception-safe cleanup."""
    layers = list(layers)
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("Provide a nonempty list of distinct decoder blocks.")
    captured, handles = {}, []

    def capture(layer):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[layer] = hidden[0, -1].detach().float().cpu().clone().numpy()
        return hook

    try:
        for layer in layers:
            validate_layer(model, layer)
            handles.append(get_decoder_layers(model)[layer].register_forward_hook(capture(layer)))
        with torch.inference_mode():
            model(**inputs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if set(captured) != set(layers):
        raise RuntimeError("Not all requested decoder blocks executed.")
    return captured


def generate_absolute(model, tokenizer, direction, layer, prompt, alpha,
                      max_new_tokens=256, system_prompt=SYSTEM_PROMPT, return_metadata=False):
    """Apply h' = h + alpha*v at all processed positions, including prefill.

    Raw alpha may exceed six for diagnostic sweeps. Physiological callers must
    clip the stress index before calling this function.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise ValueError("Alpha must be finite.")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")
    validate_layer(model, layer)
    width = getattr(getattr(model, "config", None), "hidden_size", None)
    vector = validate_direction(direction, width)
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(input_device(model))

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[-1] != vector.numel():
            raise ValueError("Vector width does not match the hooked activation.")
        changed = hidden + alpha * vector.to(device=hidden.device, dtype=hidden.dtype)
        return (changed,) + output[1:] if isinstance(output, tuple) else changed

    handle = None
    try:
        if alpha != 0:
            handle = get_decoder_layers(model)[layer].register_forward_hook(hook)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                       do_sample=False, use_cache=True,
                                       pad_token_id=tokenizer.eos_token_id)
    finally:
        if handle is not None:
            handle.remove()
    new_ids = generated[0, inputs.input_ids.shape[1]:]
    response = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    if not return_metadata:
        return response
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    ended = bool(len(new_ids) and new_ids[-1].item() in eos_ids)
    return response, {"generated_tokens": len(new_ids), "word_count": len(response.split()),
                      "finish_reason": "eos" if ended else "length" if len(new_ids) >= max_new_tokens else "stopped"}


def load_probe(model_name, results_dir=RESULTS_DIR, allow_legacy=False):
    """Strict corrected artifacts by default; legacy fallback requires opt-in."""
    model_dir = Path(results_dir) / model_name.replace("/", "_")
    with open(model_dir / "best_config.json", encoding="utf-8") as stream:
        config = json.load(stream)
    layer = config.get("best_layer")
    if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
        raise ValueError("Configuration has no valid decoder block index.")
    corrected = (config.get("schema_version") == SCHEMA_VERSION
                 and config.get("layer_indexing") == LAYER_INDEXING
                 and config.get("activation_position") == "block_output"
                 and config.get("steering_scale") == "absolute")
    if config.get("model_name") != model_name:
        raise ValueError("Configuration belongs to another model.")
    if config.get("steering_scale") not in (None, "absolute"):
        raise ValueError("This runner only accepts absolute-steering configurations.")
    if config.get("schema_version") == SCHEMA_VERSION and not corrected:
        raise ValueError("Corrected configuration has incompatible extraction metadata.")
    if not corrected and not allow_legacy:
        raise ValueError("Legacy extraction convention; regenerate probes, or explicitly allow legacy reproduction.")
    if corrected:
        relative = Path(config["probe_file"])
        probe = (model_dir / relative).resolve()
        if relative.is_absolute() or not probe.is_relative_to(model_dir.resolve()):
            raise ValueError("Probe path must remain inside its model directory.")
        if sha256_file(probe) != config.get("probe_sha256"):
            raise ValueError("Probe checksum does not match its configuration.")
    else:
        candidates = [model_dir / "probes" / f"empathy_direction_layer_{layer}.npy"]
        old_path = config.get("probe_path")
        if old_path:
            candidates.append(Path(old_path))
        # Shared legacy vectors are accepted only in explicit reproduction mode.
        candidates.append(Path(results_dir) / "probes" / f"empathy_direction_layer_{layer}.npy")
        probe = next((p for p in candidates if p.is_file()), None)
        if probe is None:
            raise FileNotFoundError("No probe found for the legacy configuration.")
    vector = validate_direction(np.load(probe, allow_pickle=False))
    return layer, vector, probe, config


def run_manifest(model, model_name, probe_path, layer, **settings):
    import transformers
    return {
        "schema_version": SCHEMA_VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name, "model_revision": getattr(model.config, "_commit_hash", None),
        "layer": layer, "layer_indexing": LAYER_INDEXING, "activation_position": "block_output",
        "steering_scale": "absolute", "steering_positions": "all_processed_positions",
        "probe_sha256": sha256_file(probe_path), "system_prompt": SYSTEM_PROMPT,
        "python_version": platform.python_version(), "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "model_dtype": str(next(model.parameters()).dtype),
        "runtime_source_sha256": sha256_file(Path(__file__)), "settings": settings,
    }


def fresh_run_dir(results_dir=RESULTS_DIR, prefix="run"):
    name = f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    path = Path(results_dir) / "runs" / name
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    """Write portable JSON; non-finite metric values become explicit nulls."""
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, (float, np.floating)):
            return float(item) if math.isfinite(item) else None
        if isinstance(item, np.integer):
            return int(item)
        return item
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding="utf-8")
