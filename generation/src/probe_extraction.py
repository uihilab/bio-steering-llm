"""Unit mean-difference vectors from zero-based decoder block outputs."""
import json
from pathlib import Path
import numpy as np
from tqdm import tqdm

if __package__:
    from .runtime import PROJECT_ROOT, RESULTS_DIR, capture_block_outputs, input_device, load_model, resolve_device, sha256_file
else:
    from runtime import PROJECT_ROOT, RESULTS_DIR, capture_block_outputs, input_device, load_model, resolve_device, sha256_file


class EmpathyProbeExtractor:
    def __init__(self, model_name, layers_to_extract, device="auto", use_4bit=False,
                 data_dir=None, results_dir=None, revision=None):
        if use_4bit:
            raise ValueError("Quantized extraction needs a separately specified experiment.")
        self.model_name = model_name
        self.layers_to_extract = list(layers_to_extract)
        self.device_str = device
        self.device = resolve_device(device)
        self.revision = revision
        self.data_dir = Path(data_dir or PROJECT_ROOT / "data")
        self.probes_dir = Path(results_dir or RESULTS_DIR / "corrected") / model_name.replace("/", "_") / "probes"
        self.model = self.tokenizer = None

    def _load_model(self):
        self.model, self.tokenizer, self.device = load_model(self.model_name, self.device_str, self.revision)

    def _pairs(self, path):
        with open(path, encoding="utf-8") as stream:
            pairs = [json.loads(line) for line in stream if line.strip()]
        if not pairs:
            raise ValueError(f"No contrastive pairs in {path}")
        for pair in pairs:
            for field in ("empathic_text", "non_empathic_text"):
                if not isinstance(pair.get(field), str) or not pair[field].strip():
                    raise ValueError(f"Missing or empty {field} in {path}")
        return pairs

    def _activations(self, text):
        inputs = self.tokenizer(text, return_tensors="pt").to(input_device(self.model))
        return capture_block_outputs(self.model, inputs, self.layers_to_extract)

    def train_probes(self, train_pairs_path=None):
        if self.model is None or self.tokenizer is None:
            self._load_model()
        path = Path(train_pairs_path or self.data_dir / "contrastive_pairs" / "train_pairs.jsonl")
        pairs = self._pairs(path)
        differences = {layer: [] for layer in self.layers_to_extract}
        for pair in tqdm(pairs, desc="Extracting block outputs"):
            empathic = self._activations(pair["empathic_text"])
            neutral = self._activations(pair["non_empathic_text"])
            for layer in self.layers_to_extract:
                differences[layer].append(empathic[layer] - neutral[layer])
        self.probes_dir.mkdir(parents=True, exist_ok=True)
        probes = {}
        for layer, values in differences.items():
            direction = np.mean(values, axis=0)
            norm = np.linalg.norm(direction)
            if not np.isfinite(direction).all() or not np.isfinite(norm) or norm <= 0:
                raise ValueError(f"Degenerate contrastive direction at block {layer}")
            probes[layer] = (direction / norm).astype(np.float32)
            np.save(self.probes_dir / f"empathy_direction_layer_{layer}.npy", probes[layer])
        self.training_metadata = {
            "training_pairs": len(pairs), "training_data_sha256": sha256_file(path),
            "model_revision": getattr(self.model.config, "_commit_hash", None),
            "probe_token_position": "last", "activation_position": "block_output",
            "extraction_format": "raw_response_text",
        }
        return probes

    def evaluate_probes(self, probes, test_pairs_path=None):
        if self.model is None or self.tokenizer is None:
            self._load_model()
        path = Path(test_pairs_path or self.data_dir / "contrastive_pairs" / "test_pairs.jsonl")
        pairs = self._pairs(path)
        correct = {layer: 0 for layer in probes}
        for pair in tqdm(pairs, desc="Validating directions"):
            empathic = self._activations(pair["empathic_text"])
            neutral = self._activations(pair["non_empathic_text"])
            for layer, direction in probes.items():
                correct[layer] += int(np.dot(empathic[layer], direction) > np.dot(neutral[layer], direction))
        return {layer: count / len(pairs) for layer, count in correct.items()}

    def project_onto_direction(self, texts, direction, layer):
        """Diagnostic projections using the same block-output convention."""
        if self.model is None or self.tokenizer is None:
            self._load_model()
        vector = np.asarray(direction.cpu() if hasattr(direction, "cpu") else direction)
        scores = []
        for text in texts:
            inputs = self.tokenizer(text, return_tensors="pt").to(input_device(self.model))
            hidden = capture_block_outputs(self.model, inputs, [layer])[layer]
            if vector.shape != hidden.shape:
                raise ValueError("Projection vector has incompatible dimensions.")
            scores.append(float(np.dot(hidden, vector)))
        return np.asarray(scores)
