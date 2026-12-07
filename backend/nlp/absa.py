"""Lightweight supervised aspect-term matching and aspect polarity models."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from backend.nlp.sentiment import _linear_feature_evidence


@lru_cache(maxsize=2)
def _load_model(path: str):
    import joblib
    return joblib.load(path)


def _find_spans(text: str, terms: list[dict]) -> list[dict]:
    folded = text.casefold()
    matches = []
    for term in terms:
        value = term["term"]
        needle = value.casefold()
        if not needle or needle == "null":
            continue
        start = 0
        while True:
            at = folded.find(needle, start)
            if at < 0:
                break
            end = at + len(needle)
            if value.isascii():
                before = folded[at - 1] if at else " "
                after = folded[end] if end < len(folded) else " "
                if before.isalnum() or after.isalnum():
                    start = at + 1
                    continue
            matches.append({"start": at, "end": end, **term})
            start = end
    # Longest spans win when a train vocabulary contains nested terms.
    selected = []
    for match in sorted(matches, key=lambda item: (-(item["end"] - item["start"]), item["start"])):
        if any(match["start"] < item["end"] and item["start"] < match["end"] for item in selected):
            continue
        selected.append(match)
    return sorted(selected, key=lambda item: item["start"])


def extract_aspects(text: str, language_code: str = "en") -> list[dict]:
    model_root = Path(os.getenv("ABSA_MODEL_DIR", "artifacts/absa"))
    model_path = model_root / f"{language_code}.joblib"
    if not model_path.is_file():
        return []
    try:
        bundle = _load_model(str(model_path.resolve()))
        spans = _find_spans(text, bundle["terms"])
        if not spans:
            return []
        model = bundle["classifier"]
        features = [f"{text} [ASPECT] {span['term']}" for span in spans]
        polarities = model.predict(features)
        probabilities = model.predict_proba(features)
        classifier = model.named_steps["classifier"]
        vectorizer = model.named_steps["tfidf"]
        output = []
        for span, label, values, feature_text in zip(spans, polarities, probabilities, features):
            probs = {str(class_name): float(value) for class_name, value in zip(classifier.classes_, values)}
            output.append({"aspect": span["category"], "aspect_term": span["term"],
                           "sentiment": str(label), "start": span["start"], "end": span["end"],
                           "method": "mabsa_supervised_term_match_and_polarity", "language": language_code,
                           "explanation": _linear_feature_evidence(feature_text, vectorizer, classifier,
                                                                   str(label), probs, limit=4)})
        return output
    except (ImportError, OSError, ValueError, KeyError):
        return []


def is_model_available(language_code: str) -> bool:
    return (Path(os.getenv("ABSA_MODEL_DIR", "artifacts/absa")) / f"{language_code}.joblib").is_file()
