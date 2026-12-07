"""Optional lightweight multilingual emotion classifier trained on XED."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

LABELS = ("anger", "anticipation", "disgust", "fear", "joy", "sadness", "surprise", "trust")
SUPPORTED_LANGUAGES = {"en", "de", "es", "fr"}


@lru_cache(maxsize=1)
def _load_model(path: str):
    import joblib
    return joblib.load(path)


def predict_emotions(text: str, language_code: str = "en") -> dict:
    model_path = Path(os.getenv("EMOTION_MODEL_PATH", "artifacts/emotion_xed.joblib"))
    if language_code not in SUPPORTED_LANGUAGES:
        return {"status": "unsupported_language", "predictions": [],
                "note": "The lightweight emotion model has been evaluated for English, German, Spanish, and French only."}
    if not model_path.is_file():
        return {"status": "not_configured", "predictions": [],
                "note": "Train the optional CPU emotion model with scripts/train_phase3.py."}
    try:
        model = _load_model(str(model_path.resolve()))
        scores = model.decision_function([text])[0]
        vectorizer = model.named_steps["tfidf"]
        classifier = model.named_steps["classifier"]
        vector = vectorizer.transform([text])
        feature_names = vectorizer.get_feature_names_out()
        predictions = []
        for index, (label, score) in enumerate(zip(LABELS, scores)):
            if score <= 0:
                continue
            weights = classifier.estimators_[index].coef_[0]
            contributions = vector.multiply(weights).toarray().ravel()
            top = sorted((i for i, value in enumerate(contributions) if value > 0),
                         key=lambda i: contributions[i], reverse=True)[:4]
            predictions.append({"label": label, "score": round(float(score), 4),
                                "evidence": [{"feature": str(feature_names[i]),
                                              "contribution": round(float(contributions[i]), 5)} for i in top]})
        predictions.sort(key=lambda item: item["score"], reverse=True)
        return {"status": "ok", "predictions": predictions,
                "model": "tfidf_char_ovr_xed_v1", "score_kind": "uncalibrated_margin",
                "note": "Multi-label XED emotion predictions; scores are ranking margins, not probabilities. Subtitle domain differs from customer reviews."}
    except (ImportError, OSError, ValueError) as exc:
        return {"status": "model_unavailable", "predictions": [], "note": f"Emotion model unavailable: {exc}"}
