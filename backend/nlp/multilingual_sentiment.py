"""Optional CPU multilingual sentiment model for a broader language slice.

The candidate checkpoint is directly trained/evaluated for 12 languages. It is
not treated as universal; callers must explicitly opt in and inspect its status.
"""

from __future__ import annotations

from functools import lru_cache

MODEL_ID = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
SUPPORTED_LANGUAGES = {
    "ar", "de", "en", "es", "fr", "hi", "id", "it", "ja", "ms", "pt", "zh",
}


@lru_cache(maxsize=1)
def _load_model(model_id: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, local_files_only=True)
    except OSError:
        # First use may download roughly 540 MB of weights; keep it opt-in in the UI.
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.to("cpu")
    model.eval()
    return tokenizer, model


def predict_multilingual_sentiment(text: str, language_code: str) -> dict:
    if language_code not in SUPPORTED_LANGUAGES:
        return {
            "status": "unsupported_language", "label": None, "confidence": None,
            "probabilities": {}, "model": MODEL_ID,
            "note": "This direct multilingual sentiment checkpoint lists 12 languages; translate this feedback or use an evaluated project model.",
        }
    try:
        import torch

        tokenizer, model = _load_model(MODEL_ID)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        with torch.inference_mode():
            logits = model(**inputs).logits[0]
            probabilities = torch.softmax(logits, dim=-1).tolist()
        labels = model.config.id2label
        by_label = {str(labels.get(index, labels.get(str(index), f"LABEL_{index}"))).lower(): round(float(score), 4)
                    for index, score in enumerate(probabilities)}
        label = max(by_label, key=by_label.get)
        if label not in {"positive", "neutral", "negative"}:
            return {
                "status": "invalid_model_labels", "label": None, "confidence": None,
                "probabilities": by_label, "model": MODEL_ID,
                "note": f"Unexpected sentiment labels returned by {MODEL_ID}.",
            }
        return {
            "status": "ok", "label": label, "confidence": by_label[label],
            "probabilities": by_label, "model": MODEL_ID,
            "explanation": {
                "status": "unavailable", "method": None, "features": [],
                "note": "This transformer checkpoint does not expose validated token-level explanations.",
            },
            "note": "Candidate multilingual checkpoint; its source-language/domain performance has not been evaluated on this project’s data.",
        }
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return {
            "status": "model_unavailable", "label": None, "confidence": None,
            "probabilities": {}, "model": MODEL_ID,
            "note": f"Optional multilingual sentiment model could not load: {type(exc).__name__}. Install requirements-models and check network/cache and available memory.",
        }
