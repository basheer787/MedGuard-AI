"""Load a trained classical baseline; never return made-up sentiment labels."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


class ModelUnavailableError(RuntimeError):
    pass


def _linear_feature_evidence(text: str, vectorizer, classifier, predicted: str,
                             probabilities: dict[str, float], limit: int = 6) -> dict:
    """Exact signed feature contributions to the predicted-vs-runner-up logit margin."""
    import numpy as np

    classes = [str(label) for label in classifier.classes_]
    if predicted not in classes or not hasattr(classifier, "coef_"):
        return {"status": "unavailable", "method": None, "features": [],
                "note": "This classifier does not expose a supported linear explanation."}
    runner_up = max((label for label in classes if label != predicted),
                    key=lambda label: probabilities.get(label, 0.0), default=None)
    if runner_up is None:
        return {"status": "unavailable", "method": None, "features": [], "note": "No comparison class is available."}
    weights = np.asarray(classifier.coef_)
    pred_index, other_index = classes.index(predicted), classes.index(runner_up)
    if weights.shape[0] == 1 and len(classes) == 2:
        delta = weights[0] * (1 if pred_index == 1 else -1)
    else:
        delta = weights[pred_index] - weights[other_index]
    vector = vectorizer.transform([text])
    contributions = np.asarray(vector.multiply(delta).toarray()).ravel()
    features = vectorizer.get_feature_names_out()
    nonzero = np.flatnonzero(contributions)
    positive = sorted(nonzero[contributions[nonzero] > 0], key=lambda index: contributions[index], reverse=True)[:limit]
    negative = sorted(nonzero[contributions[nonzero] < 0], key=lambda index: contributions[index])[:limit]
    return {"status": "available", "method": "linear_tfidf_logit_contribution",
            "contrast": f"{predicted} vs {runner_up}",
            "supporting_features": [{"feature": str(features[i]), "contribution": round(float(contributions[i]), 5)} for i in positive],
            "opposing_features": [{"feature": str(features[i]), "contribution": round(float(contributions[i]), 5)} for i in negative],
            "note": "Signed TF-IDF feature contributions to the selected-vs-runner-up linear logit margin; these are model features, not causal explanations."}


@lru_cache(maxsize=2)
def _load_bundle(path: str):
    import joblib
    return joblib.load(path)


@lru_cache(maxsize=1)
def _load_embedding_encoder(model_id: str, revision: str):
    """Load the pinned multilingual encoder, reusing local weights when possible."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    try:
        model_dir = snapshot_download(repo_id=model_id, revision=revision, local_files_only=True)
    except OSError:
        model_dir = snapshot_download(repo_id=model_id, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    encoder = AutoModel.from_pretrained(model_dir, local_files_only=True)
    encoder.eval()
    return tokenizer, encoder


def _predict_embeddings(text: str, bundle_path: Path) -> dict:
    import torch

    bundle = _load_bundle(str(bundle_path.resolve()))
    tokenizer, encoder = _load_embedding_encoder(bundle["model_id"], bundle["model_revision"])
    encoded = tokenizer(text, return_tensors="pt", truncation=True,
                        max_length=int(bundle.get("max_length", 128)))
    with torch.inference_mode():
        hidden = encoder(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        vector = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
    classifier = bundle["classifier"]
    probabilities = classifier.predict_proba(vector)[0]
    labels = list(classifier.classes_)
    order = sorted(range(len(probabilities)), key=lambda i: float(probabilities[i]), reverse=True)
    return {
        "label": str(labels[order[0]]),
        "confidence": round(float(probabilities[order[0]]), 4),
        "probabilities": {str(labels[i]): round(float(probabilities[i]), 4) for i in range(len(labels))},
        "model": bundle.get("model_name", "multilingual_minilm_embeddings_logistic_regression"),
        "explanation": {"status": "unavailable", "method": None, "features": [],
                        "note": "The selected embedding model is nonlinear in the original words; no token attribution is configured."},
    }


def _predict_review_tfidf(text: str, bundle_path: Path) -> dict:
    bundle = _load_bundle(str(bundle_path.resolve()))
    probabilities = bundle["classifier"].predict_proba(
        bundle["vectorizer"].transform([text]))[0]
    labels = list(bundle["classifier"].classes_)
    order = sorted(range(len(probabilities)), key=lambda i: float(probabilities[i]), reverse=True)
    probabilities_by_label = {str(labels[i]): round(float(probabilities[i]), 4) for i in range(len(labels))}
    result = {
        "label": str(labels[order[0]]),
        "confidence": round(float(probabilities[order[0]]), 4),
        "probabilities": probabilities_by_label,
        "model": bundle.get("model_name", "multilingual_character_tfidf_logistic_regression"),
    }
    result["explanation"] = _linear_feature_evidence(
        text, bundle["vectorizer"], bundle["classifier"], result["label"], probabilities_by_label)
    return result


def predict_sentiment(text: str, model_path: str = "artifacts/sentiment_baseline.joblib",
                      *, model_domain: str = "auto") -> dict:
    if model_domain not in {"auto", "review", "tweet"}:
        raise ValueError("model_domain must be 'auto', 'review', or 'tweet'.")
    path = Path(model_path)
    review_embedding_path = path.with_name("sentiment_review_embeddings.joblib")
    review_baseline_path = path.with_name("sentiment_review_baseline.joblib")
    embedding_path = path.with_name("sentiment_embeddings.joblib")
    fallback_note = None
    use_embeddings = os.getenv("SENTIMENT_USE_EMBEDDINGS", "true").lower() not in {"0", "false", "no"}
    if use_embeddings and model_domain in {"auto", "review"} and review_embedding_path.is_file():
        try:
            return _predict_embeddings(text, review_embedding_path)
        except Exception as exc:
            fallback_note = f"Review-domain MiniLM unavailable; used its character TF-IDF model instead ({type(exc).__name__})."
    if model_domain in {"auto", "review"} and review_baseline_path.is_file():
        result = _predict_review_tfidf(text, review_baseline_path)
        if fallback_note:
            result["fallback_note"] = fallback_note
        return result
    if model_domain == "review":
        raise ModelUnavailableError("The customer-review sentiment model is not available.")
    if use_embeddings and embedding_path.is_file():
        try:
            return _predict_embeddings(text, embedding_path)
        except Exception as exc:
            fallback_note = f"MiniLM unavailable; used the TF-IDF baseline instead ({type(exc).__name__})."
    if not path.is_file():
        raise ModelUnavailableError(
            "No trained sentiment model is available. Train it with scripts/train_evaluate.py and a licensed labeled CSV."
        )
    try:
        bundle = _load_bundle(str(path.resolve()))
    except ImportError as exc:
        raise ModelUnavailableError("Install project requirements to load the trained model") from exc
    model = bundle["model"]
    scores = model.predict_proba([text])[0]
    labels = list(model.classes_)
    order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
    probabilities_by_label = {str(labels[i]): round(float(scores[i]), 4) for i in range(len(labels))}
    result = {
        "label": str(labels[order[0]]),
        "confidence": round(float(scores[order[0]]), 4),
        "probabilities": probabilities_by_label,
        "model": bundle.get("model_name", "tfidf_logistic_regression"),
    }
    pipeline = bundle["model"]
    result["explanation"] = _linear_feature_evidence(
        text, pipeline.named_steps["tfidf"], pipeline.named_steps["classifier"],
        result["label"], probabilities_by_label)
    if fallback_note:
        result["fallback_note"] = fallback_note
    return result
