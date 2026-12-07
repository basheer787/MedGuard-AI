import unittest
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from backend.nlp.emotion import predict_emotions
from backend.nlp.absa import _find_spans
from backend.nlp.complaints import classify_complaint
from backend.nlp.correction import correct_text
from backend.nlp.emojis import analyze_emojis
from backend.nlp.keywords import extract_aspects, extract_keywords
from backend.nlp.language import detect_language
from backend.nlp.preprocessing import normalize_text, validate_text
from backend.nlp.sentiment import _linear_feature_evidence
from backend.services.analyzer import analyze_feedback
from backend.database.repository import count_feedback, list_feedback, save


class PreprocessingTests(unittest.TestCase):
    def test_normalization_preserves_negation(self):
        self.assertEqual(normalize_text("  NOT   good https://example.com "), "NOT good <URL>")

    def test_empty_text_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_text("  ")

    def test_length_limit(self):
        with self.assertRaises(ValueError):
            validate_text("long text", max_chars=4)


class LanguageTests(unittest.TestCase):
    def test_devanagari_script_hint(self):
        # Force the lightweight fallback even when the optional fastText model
        # has been downloaded into the workspace.
        result = detect_language("यह उत्पाद बहुत अच्छा है", model_path="missing.lid.176.ftz")
        self.assertEqual(result.code, "hi")
        self.assertEqual(result.method, "unicode_script")

    def test_fasttext_model_path_uses_native_predictions(self):
        class NativeModel:
            class Native:
                @staticmethod
                def predict(text, k, threshold, on_unicode_error):
                    return [(0.98, "__label__es")]
            f = Native()

        with tempfile.NamedTemporaryFile() as model_file:
            with patch("backend.nlp.language._load_fasttext", return_value=NativeModel()):
                result = detect_language("el producto llegó tarde", model_path=model_file.name)
        self.assertEqual(result.code, "es")
        self.assertEqual(result.method, "fasttext_lid176")
        self.assertAlmostEqual(result.confidence, 0.98)

    def test_empty_is_uncertain(self):
        self.assertTrue(detect_language("").uncertain)


class ExtractionTests(unittest.TestCase):
    def test_keywords_are_returned(self):
        result = extract_keywords("delivery delivery excellent product quality")
        self.assertIn("delivery", {item["term"] for item in result})

    def test_aspect_baseline_marks_method(self):
        result = extract_aspects("The delivery was late")
        self.assertEqual(result[0]["sentiment"], "negative")
        self.assertEqual(result[0]["method"], "clause_lexicon_baseline")

    def test_mixed_aspects_get_clause_local_polarity(self):
        result = {row["aspect"]: row["sentiment"] for row in
                  extract_aspects("Delivery was very late, but the camera is excellent")}
        self.assertEqual(result["delivery"], "negative")
        self.assertEqual(result["product_quality"], "positive")

    def test_negation_flips_simple_lexicon_polarity(self):
        result = extract_aspects("The camera is not good")
        self.assertEqual(result[0]["sentiment"], "negative")

    def test_emotion_is_not_fabricated(self):
        missing_model = str(Path(tempfile.gettempdir()) / "nlp-ca3-no-emotion-model.joblib")
        with patch.dict(os.environ, {"EMOTION_MODEL_PATH": missing_model}):
            result = predict_emotions("I am very happy")
        self.assertEqual(result["status"], "not_configured")
        self.assertEqual(result["predictions"], [])

    def test_absa_matcher_uses_exact_surface_terms_and_longest_span(self):
        spans = _find_spans("The battery life is good", [
            {"term": "battery", "category": "battery"},
            {"term": "battery life", "category": "battery"},
        ])
        self.assertEqual([(item["term"], item["start"], item["end"]) for item in spans],
                         [("battery life", 4, 16)])

    def test_linear_explanation_returns_signed_model_features(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        texts = ["great product", "excellent quality", "bad product", "terrible quality"]
        labels = ["positive", "positive", "negative", "negative"]
        vectorizer = TfidfVectorizer(ngram_range=(1, 1))
        matrix = vectorizer.fit_transform(texts)
        classifier = LogisticRegression(random_state=42).fit(matrix, labels)
        probabilities = {"positive": 0.9, "negative": 0.1}
        result = _linear_feature_evidence("great terrible", vectorizer, classifier,
                                          "positive", probabilities)
        self.assertEqual(result["status"], "available")
        self.assertTrue(result["supporting_features"])
        self.assertTrue(result["opposing_features"])


class CorrectionAndEmojiTests(unittest.TestCase):
    def test_custom_slang_dictionary_corrections(self):
        result = correct_text("wht a gud product", language_code="en")
        self.assertEqual(result["text"], "what a good product")
        self.assertEqual([item["original"] for item in result["changes"]], ["wht", "gud"])
        self.assertTrue(all(item["method"] == "custom_slang" for item in result["changes"]))

    def test_symspell_corrects_a_non_dictionary_typo(self):
        result = correct_text("The quik brown fox", language_code="en")
        self.assertEqual(result["text"], "The quick brown fox")
        self.assertEqual(result["changes"][0]["method"], "symspell")

    def test_correction_can_be_disabled_and_is_english_only(self):
        disabled = correct_text("wht a gud product", language_code="en", enabled=False)
        hindi = correct_text("यह उत्पाद अच्छा है", language_code="hi")
        self.assertEqual(disabled["status"], "disabled")
        self.assertEqual(disabled["text"], "wht a gud product")
        self.assertEqual(hindi["status"], "unsupported_language")
        self.assertEqual(hindi["text"], "यह उत्पाद अच्छा है")

    def test_crying_emoji_is_context_dependent_in_positive_text(self):
        result = analyze_emojis("I am so happy today 😭❤️", text_sentiment="positive")
        self.assertEqual([item["emoji"] for item in result["emojis"]], ["😭", "❤️"])
        self.assertIn("overwhelming happiness", result["emojis"][0]["interpretation"])
        self.assertFalse(result["text_emoji_disagreement"])
        self.assertEqual(result["final_sentiment_source"], "text_sentiment_model")

    def test_emoji_package_extracts_descriptions_and_positions(self):
        result = analyze_emojis("Great 😍", text_sentiment="positive")
        self.assertEqual(result["status"], "analyzed")
        self.assertEqual(result["emojis"][0]["position"], 6)
        self.assertEqual(result["emojis"][0]["description"], "smiling face with heart-eyes")

    def test_crying_emoji_supports_negative_context(self):
        result = analyze_emojis("I lost my money 😭", text_sentiment="negative")
        self.assertIn("distress", result["emojis"][0]["interpretation"])

    def test_negated_positive_word_does_not_create_positive_emoji_context(self):
        result = analyze_emojis("I am not happy with this 😭", text_sentiment="negative")
        self.assertIn("distress", result["emojis"][0]["interpretation"])

    def test_angry_emoji_disagreement_is_reported(self):
        result = analyze_emojis("Amazing service 😡", text_sentiment="positive")
        self.assertTrue(result["text_emoji_disagreement"])
        self.assertIn("mismatch", result["emojis"][0]["interpretation"])

    def test_analyzer_integrates_custom_corrections_and_emoji_signals(self):
        missing_model = str(Path(tempfile.gettempdir()) / "nlp-ca3-no-sentiment-model.joblib")
        result = analyze_feedback(
            "wht a gud product 😍 but delivery is too late 😭",
            language_override="en", sentiment_model_path=missing_model,
        )
        self.assertEqual(result["corrected_text"], "what a good product 😍 but delivery is too late 😭")
        self.assertEqual(len(result["corrections"]), 2)
        self.assertEqual([item["emoji"] for item in result["emoji_signals"]["emojis"]], ["😍", "😭"])


class ComplaintRuleTests(unittest.TestCase):
    def test_category_and_urgency_are_separate_rule_signals(self):
        result = classify_complaint("The delivery is late and is a safety risk", "en")
        self.assertEqual(result["categories"][0]["category"], "delivery_issue")
        self.assertEqual(result["urgency"], "high")
        self.assertEqual(result["status"], "rules_baseline")

    def test_negated_urgency_phrase_does_not_raise_high_level(self):
        result = classify_complaint("This product is not a safety risk", "en")
        self.assertEqual(result["urgency"], "low")

    def test_hindi_refund_phrase_is_recognized(self):
        result = classify_complaint("मुझे पैसे वापस चाहिए", "hi")
        self.assertIn("refund_issue", [item["category"] for item in result["categories"]])
        self.assertEqual(result["urgency"], "medium")


class PipelineTests(unittest.TestCase):
    def test_opt_in_multilingual_sentiment_uses_the_candidate_route(self):
        candidate = {"status": "ok", "label": "positive", "confidence": 0.82,
                    "probabilities": {"positive": 0.82, "neutral": 0.12, "negative": 0.06},
                    "model": "test-multilingual-model"}
        with patch("backend.services.analyzer.predict_multilingual_sentiment", return_value=candidate) as predictor:
            result = analyze_feedback("This is a good test message", language_override="it",
                                      enable_multilingual_sentiment=True)
        predictor.assert_called_once()
        self.assertEqual(result["sentiment"]["label"], "positive")
        self.assertEqual(result["sentiment"]["model"], "test-multilingual-model")
        self.assertEqual(result["sentiment"]["domain"], "multilingual_candidate")

    def test_pipeline_returns_explicit_untrained_status(self):
        missing_model = str(Path(tempfile.gettempdir()) / "nlp-ca3-no-sentiment-model.joblib")
        result = analyze_feedback("Delivery was late", sentiment_model_path=missing_model)
        self.assertEqual(result["sentiment"]["status"], "model_unavailable")
        self.assertIsNone(result["sentiment"]["label"])
        self.assertEqual(result["feedback_text"], "Delivery was late")
        self.assertEqual(result["original_text"], "Delivery was late")
        self.assertEqual(result["normalized_text"], "Delivery was late")
        self.assertEqual(result["raw_text_status"], "exact_input")
        self.assertEqual(result["aspects"][0]["sentiment"], "negative")
        self.assertGreaterEqual(result["analysis_metadata"]["latency_ms"], 0)
        self.assertEqual(result["analysis_metadata"]["runtime_device"], "cpu")
        self.assertIn("sentiment", result["analysis_metadata"]["statuses"])
        self.assertNotIn("feedback_text", result["analysis_metadata"])

    def test_pipeline_preserves_original_separately_from_normalized_text(self):
        missing_model = str(Path(tempfile.gettempdir()) / "nlp-ca3-no-sentiment-model.joblib")
        result = analyze_feedback("  NOT   good https://example.com ", sentiment_model_path=missing_model)
        self.assertEqual(result["original_text"], "  NOT   good https://example.com ")
        self.assertEqual(result["normalized_text"], "NOT good <URL>")
        self.assertEqual(result["feedback_text"], result["normalized_text"])

    def test_sqlite_record_round_trip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {"FEEDBACK_DB_PATH": str(Path(temp_dir) / "test.sqlite3")}):
                save({"feedback_text": "Sample feedback", "language": {"code": "en", "confidence": 0.9},
                      "original_text": "  Sample   feedback ", "normalized_text": "Sample feedback",
                      "translation": {}, "sentiment": {"status": "model_unavailable"},
                      "keywords": [{"term": "sample"}], "aspects": [],
                      "emotions": {"status": "not_configured"},
                      "complaint_analysis": {"status": "rules_baseline", "urgency": "low"},
                      "analysis_metadata": {"trace_version": "1", "latency_ms": 12.5,
                                             "fallback_used": False, "statuses": {"sentiment": "ok"}},
                      "emoji_signals": {"status": "analyzed_fallback", "emojis": []}})
                result = list_feedback()
                self.assertEqual(count_feedback(), 1)
                self.assertEqual(result[0]["feedback_text"], "Sample feedback")
                self.assertEqual(result[0]["original_text"], "  Sample   feedback ")
                self.assertEqual(result[0]["normalized_text"], "Sample feedback")
                self.assertEqual(result[0]["raw_text_status"], "exact_input")
                self.assertEqual(result[0]["keywords"][0]["term"], "sample")
                self.assertEqual(result[0]["emoji_signals"]["emojis"], [])
                self.assertEqual(result[0]["complaint_analysis"]["urgency"], "low")
                self.assertEqual(result[0]["analysis_metadata"]["latency_ms"], 12.5)
                self.assertEqual(result[0]["correction_status"], "not_run")

    def test_existing_sqlite_rows_are_migrated_without_claiming_exact_raw_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "legacy.sqlite3"
            import sqlite3
            db = sqlite3.connect(db_path)
            db.execute("""CREATE TABLE feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT, source_id TEXT, feedback_text TEXT NOT NULL,
                product TEXT, detected_language TEXT, language_confidence REAL, translated_text TEXT,
                sentiment TEXT, sentiment_confidence REAL, sentiment_probabilities TEXT,
                sentiment_model TEXT, sentiment_status TEXT, keywords TEXT NOT NULL, aspects TEXT NOT NULL,
                emotions TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )""")
            db.execute("INSERT INTO feedback (feedback_text, keywords, aspects, emotions) VALUES (?, ?, ?, ?)",
                       ("Already normalized", "[]", "[]", "{}"))
            db.commit()
            db.close()

            with patch.dict(os.environ, {"FEEDBACK_DB_PATH": str(db_path), "DATABASE_URL": ""}):
                result = list_feedback()[0]

            self.assertEqual(result["feedback_text"], "Already normalized")
            self.assertEqual(result["normalized_text"], "Already normalized")
            self.assertEqual(result["original_text"], "Already normalized")
            self.assertEqual(result["raw_text_status"], "legacy_normalized_only")
            self.assertEqual(result["correction_status"], "not_run_legacy")


if __name__ == "__main__":
    unittest.main()
