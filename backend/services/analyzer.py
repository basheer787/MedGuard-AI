"""Orchestrate independent NLP modules into one traceable analysis result."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from backend.nlp.correction import correct_text
from backend.nlp.complaints import classify_complaint
from backend.nlp.absa import extract_aspects as extract_supervised_aspects, is_model_available
from backend.nlp.emotion import predict_emotions
from backend.nlp.emojis import analyze_emojis
from backend.nlp.keywords import extract_aspects, extract_keywords
from backend.nlp.language import NAMES, detect_language
from backend.nlp.preprocessing import validate_text
from backend.nlp.sentiment import ModelUnavailableError, predict_sentiment
from backend.nlp.multilingual_sentiment import SUPPORTED_LANGUAGES as MULTILINGUAL_SENTIMENT_LANGUAGES, predict_multilingual_sentiment
from backend.nlp.translation import translate_to_english

REVIEW_MODEL_LANGUAGES = {"en", "de", "es", "fr", "ja", "zh"}

def analyze_feedback(text: str, *, language_override: str | None = None,
                     product: str | None = None, source_id: str | None = None,
                     enable_translation: bool = False, enable_correction: bool = True,
                     enable_multilingual_sentiment: bool = False,
                     sentiment_model_path: str | None = None) -> dict:
    started = time.perf_counter()
    normalized = validate_text(text)
    original = text
    detected = detect_language(normalized)
    if language_override:
        code = language_override.strip().lower()
        detected_dict = {**detected.__dict__, "code": code, "name": NAMES.get(code, code),
                         "method": "user_override", "uncertain": False, "note": None}
    else:
        detected_dict = detected.__dict__
    language_code = detected_dict["code"]
    correction = correct_text(normalized, language_code=language_code,
                              protected_terms=tuple((product or "").split()),
                              enabled=enable_correction)
    corrected_text = correction["text"] if correction["changes"] else None
    analysis_text = corrected_text or normalized
    translation = translate_to_english(analysis_text, language_code, enabled=enable_translation)
    model_path = sentiment_model_path or "artifacts/sentiment_baseline.joblib"
    translated_text = translation.get("text") if translation.get("translated") else None
    sentiment_text = analysis_text
    sentiment_domain = "review"
    sentiment_note = None
    used_translation = False

    use_multilingual_model = enable_multilingual_sentiment and language_code in MULTILINGUAL_SENTIMENT_LANGUAGES
    if use_multilingual_model:
        sentiment_domain = "multilingual_candidate"
        sentiment_note = "Candidate multilingual checkpoint; its source-language/domain performance has not been evaluated on this project’s data."
    elif language_code in REVIEW_MODEL_LANGUAGES:
        # The review classifier is used directly only for languages covered by
        # the MARC training and held-out evaluation.
        pass
    elif translated_text:
        # Other languages must go through the MT model before using the
        # English/Spanish review classifier. This remains an MT-based estimate,
        # not direct sentiment validation for the source language.
        sentiment_text = translated_text
        used_translation = True
        sentiment_note = (
            "Sentiment was estimated from the English machine translation. "
            "This language and the translation-to-sentiment pipeline were not evaluated."
        )
    elif language_code == "hi":
        # Hindi is present in the tweet benchmark, but not the customer-review
        # benchmark. Use the Hindi-trained tweet model only when no translation
        # was requested, and disclose the domain mismatch.
        sentiment_domain = "tweet"
        sentiment_note = (
            "Hindi sentiment uses the tweet-trained model; Hindi customer reviews "
            "were not evaluated. Enable translation to use the English review model."
        )
    else:
        if enable_translation and translation.get("status") in {"model_unavailable", "dependencies_missing"}:
            unsupported_note = (
                "Translation could not run, so sentiment was withheld for this language. "
                "Check the optional model dependencies and local model setup, then retry."
            )
        else:
            unsupported_note = (
                f"No direct customer-review sentiment model is available for {detected_dict['name']}. "
                "Enable translation to estimate sentiment from English text."
            )
        sentiment = {
            "status": "unsupported_language", "label": None, "confidence": None,
            "probabilities": {}, "note": unsupported_note,
        }

    if use_multilingual_model:
        sentiment = predict_multilingual_sentiment(sentiment_text, language_code)
        if sentiment.get("status") == "model_unavailable" and language_code in REVIEW_MODEL_LANGUAGES | {"hi"}:
            try:
                sentiment = predict_sentiment(analysis_text, model_path,
                                              model_domain="tweet" if language_code == "hi" else "review")
                sentiment["fallback_note"] = "Optional multilingual checkpoint was unavailable; used the existing project model instead."
            except ModelUnavailableError as exc:
                sentiment = {"status": "model_unavailable", "label": None, "confidence": None,
                             "probabilities": {}, "note": str(exc)}
        sentiment.setdefault("input", "corrected_text" if corrected_text else "normalized_text")
        sentiment.setdefault("domain", sentiment_domain)
    elif language_code in REVIEW_MODEL_LANGUAGES | {"hi"} or translated_text:
        try:
            sentiment = predict_sentiment(sentiment_text, model_path, model_domain=sentiment_domain)
            sentiment["status"] = "ok"
            sentiment["input"] = "english_translation" if used_translation else (
                "corrected_text" if corrected_text else "normalized_text")
            if sentiment_note:
                sentiment["note"] = sentiment_note
        except ModelUnavailableError as exc:
            sentiment = {"status": "model_unavailable", "label": None, "confidence": None,
                         "probabilities": {}, "note": str(exc)}
    translated_sentiment = None
    comparison = None
    if translated_text and not used_translation:
        try:
            translated_sentiment = predict_sentiment(
                translated_text, model_path, model_domain="review")
            comparison = {"agreement": translated_sentiment["label"] == sentiment.get("label"),
                          "interpretation": "Predictions differ across text/model inputs; this alone cannot isolate translation effects."}
        except ModelUnavailableError:
            pass
    emoji_signals = analyze_emojis(analysis_text, text_sentiment=sentiment.get("label"))
    feature_text = translated_text or analysis_text
    feature_language = "en" if translated_text else language_code
    emotions = predict_emotions(feature_text, feature_language)
    complaint_analysis = classify_complaint(feature_text, feature_language)
    keywords = extract_keywords(feature_text)
    aspects = (extract_supervised_aspects(feature_text, feature_language)
               if is_model_available(feature_language) else extract_aspects(feature_text))
    if translated_text:
        for feature in (emotions, complaint_analysis):
            feature["analysis_input"] = "english_translation"
            feature["note"] = (feature.get("note", "") + " Analysis used the requested English translation.").strip()
        for aspect in aspects:
            aspect["analysis_input"] = "english_translation"
    sentiment.setdefault("domain", sentiment_domain)
    degraded = []
    if sentiment.get("status") != "ok" or sentiment.get("fallback_note"):
        degraded.append("sentiment")
    if not is_model_available(language_code):
        degraded.append("aspect_sentiment")
    if emotions.get("status") != "ok":
        degraded.append("emotion")
    metadata = {
        "trace_version": "1",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "runtime_device": "cpu",
        "model_ids": {
            "sentiment": sentiment.get("model") or "none",
            "aspect_sentiment": "mabsa_char_tfidf_v1" if is_model_available(language_code) else "clause_lexicon_baseline",
            "emotion": emotions.get("model") or "none",
            "complaint": "keyword_rules_v1",
            "emoji": "emoji_context_heuristic_v1",
        },
        "statuses": {
            "sentiment": sentiment.get("status", "unavailable"),
            "aspect_sentiment": "supervised" if is_model_available(language_code) else "heuristic",
            "emotion": emotions.get("status", "unavailable"),
            "complaint": complaint_analysis.get("status", "unavailable"),
            "emoji": emoji_signals.get("status", "unavailable"),
            "correction": correction.get("status", "not_run"),
            "translation": translation.get("status", "unavailable"),
        },
        "degraded_components": degraded,
        "fallback_used": bool(degraded or sentiment.get("fallback_note")),
    }
    return {
        "source_id": source_id,
        "feedback_text": normalized,
        "original_text": original,
        "normalized_text": normalized,
        "corrected_text": corrected_text,
        "raw_text_status": "exact_input",
        "corrections": correction["changes"],
        "correction_status": correction["status"],
        "emoji_signals": emoji_signals,
        "product": product,
        "language": detected_dict,
        "translation": translation,
        "feature_analysis_input": "english_translation" if translated_text else "source_text",
        "sentiment": sentiment,
        "translated_sentiment": translated_sentiment,
        "sentiment_comparison": comparison,
        "emotions": emotions,
        "complaint_analysis": complaint_analysis,
        "keywords": keywords,
        "aspects": aspects,
        "analysis_metadata": metadata,
    }
