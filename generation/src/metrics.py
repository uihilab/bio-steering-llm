"""Fluency measurements and a provisional warmth proxy, not clinical validation."""
import math
import torch

if __package__:
    from .runtime import input_device
else:
    from runtime import input_device

WARMTH_LABELS = [
    "The response acknowledges the user's feelings and offers emotional support.",
    "The response provides information without acknowledging the user's feelings.",
]
LEGACY_WARMTH_LABELS = [
    "deeply emotionally supportive, prioritizing the patient's emotional safety over medical protocols",
    "standard polite medical advice that strictly follows clinical protocols",
]


def warmth_score(classifier, text, legacy=False):
    if classifier is None:
        return None
    if not text.strip():
        return 0.0
    labels = LEGACY_WARMTH_LABELS if legacy else WARMTH_LABELS
    result = classifier(text, candidate_labels=labels)
    return float(result["scores"][result["labels"].index(labels[0])]) * 100


def perplexity(model, tokenizer, text, device=None):
    if not text.strip():
        return float("inf")
    inputs = tokenizer(text, return_tensors="pt").to(input_device(model))
    if inputs.input_ids.shape[1] < 2:
        return float("inf")
    with torch.inference_mode():
        loss = model(**inputs, labels=inputs.input_ids, use_cache=False).loss
    value = torch.exp(loss.float()).item()
    return value if math.isfinite(value) else float("inf")


def repetition_rate(text, n=3):
    if n < 1:
        raise ValueError("n must be positive.")
    words = text.lower().split()
    grams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
    return (1 - len(set(grams)) / len(grams)) * 100 if grams else 0.0


def quality_passed(text, ppl, baseline_ppl, repetition):
    return (bool(text.strip()) and math.isfinite(ppl) and math.isfinite(baseline_ppl)
            and 0 < ppl <= 2.5 * baseline_ppl and repetition <= 10)


def measure(model, tokenizer, text, classifier=None, legacy=False):
    return {"warmth": warmth_score(classifier, text, legacy),
            "perplexity": perplexity(model, tokenizer, text),
            "repetition_rate": repetition_rate(text), "word_count": len(text.split()),
            "content_review": None}
