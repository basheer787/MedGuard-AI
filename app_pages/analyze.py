"""Single-message multilingual feedback analysis."""

from __future__ import annotations

import streamlit as st

from backend.database.repository import save
from backend.nlp.language import NAMES
from backend.services.analyzer import analyze_feedback
from app_pages.common import page_header, refresh_feedback

page_header("Analyze feedback", "Estimate language and sentiment, inspect keywords and aspects, and optionally translate to English.")

with st.form("analyze_feedback_form", clear_on_submit=False, border=True):
    text = st.text_area("Customer feedback", height=160, max_chars=10_000,
                        placeholder="Paste a review in English, Malayalam, Hindi, Spanish, or another supported language.")
    col1, col2 = st.columns(2)
    with col1:
        product = st.text_input("Product (optional)", placeholder="e.g. Wireless headphones")
    with col2:
        feedback_id = st.text_input("Feedback ID (optional)", placeholder="e.g. REV-204")
    language_options = ["Auto-detect", *sorted(NAMES.values())]
    language = st.selectbox("Language override", language_options,
                            help="Auto-detection uses writing-system clues and langdetect. Choose a language manually if the text is short, mixed, or ambiguous.")
    translate = st.checkbox("Translate non-English feedback to English", value=False,
                            help="Uses Helsinki-NLP's multilingual OPUS-MT model locally. Weights download on first use; no API key is used.")
    correct = st.checkbox("Correct English spelling and slang", value=True,
                           help="Uses the custom slang dictionary and SymSpell for English. Other languages are left unchanged.")
    submitted = st.form_submit_button("Analyze feedback", type="primary", icon=":material/auto_awesome:")

if submitted:
    if not text.strip():
        st.error("Enter feedback text before analysis.")
    else:
        lang_code = None if language == "Auto-detect" else next(
            (code for code, name in NAMES.items() if name == language), None)
        try:
            with st.spinner("Analyzing message locally…"):
                result = analyze_feedback(text, language_override=lang_code, product=product.strip() or None,
                                          source_id=feedback_id.strip() or None, enable_translation=translate,
                                          enable_correction=correct)
                result["record_id"] = save(result)
                refresh_feedback()
            st.session_state.last_analysis = result
            st.success("Analysis saved to your local project database.")
        except (ValueError, RuntimeError, TypeError) as exc:
            st.error(str(exc), icon=":material/error:")

result = st.session_state.get("last_analysis")
if result:
    st.divider()
    st.subheader("Analysis result")
    st.caption("Sentiment probabilities are research estimates, not guaranteed correctness on customer reviews.")
    s1, s2, s3 = st.columns(3)
    sentiment = result.get("sentiment", {})
    model_labels = {
        "multilingual_minilm_embeddings_logistic_regression": "Multilingual MiniLM embeddings + Logistic Regression",
        "tfidf_logistic_regression": "TF-IDF + Logistic Regression baseline",
    }
    st.caption(f"Sentiment model: {model_labels.get(sentiment.get('model'), sentiment.get('model') or 'Unavailable')}")
    s1.metric("Predicted sentiment", str(sentiment.get("label") or "Unavailable").title(), border=True)
    lang = result.get("language", {})
    s2.metric("Detected language", lang.get("name") or lang.get("code", "Unknown"), border=True)
    if lang.get("note"):
        st.caption(lang["note"])
    confidence = sentiment.get("confidence")
    s3.metric("Sentiment confidence", f"{confidence:.0%}" if confidence is not None else "—", border=True)
    if lang.get("code") == "ml":
        st.info("Malayalam was detected from its Unicode script. Detection does not mean the sentiment model has a measured Malayalam benchmark score.", icon=":material/language:")
    if sentiment.get("status") == "model_unavailable":
        st.warning(sentiment.get("note", "The sentiment model is unavailable."), icon=":material/model_training:")
    if sentiment.get("fallback_note"):
        st.info(sentiment["fallback_note"], icon=":material/info:")

    explanation = sentiment.get("explanation", {})
    with st.expander("Why this sentiment prediction?", expanded=False):
        st.caption(explanation.get("note", "No feature-level explanation is available for this model."))
        if explanation.get("contrast"):
            st.write(f"**Compared:** {explanation['contrast']}")
        if explanation.get("supporting_features"):
            st.write("**Supporting TF-IDF features:** " + ", ".join(item["feature"] for item in explanation["supporting_features"]))
        if explanation.get("opposing_features"):
            st.write("**Opposing TF-IDF features:** " + ", ".join(item["feature"] for item in explanation["opposing_features"]))
    trace = result.get("analysis_metadata", {})
    st.caption(f"Inference trace: {trace.get('latency_ms', '—')} ms · {trace.get('runtime_device', 'unknown')} · "
               f"degraded components: {', '.join(trace.get('degraded_components', [])) or 'none'}")

    with st.container(border=True):
        st.subheader("Feedback text")
        st.write("**Original:**", result.get("original_text", result.get("feedback_text", "")))
        st.write("**Normalized:**", result.get("normalized_text", result.get("feedback_text", "")))
        corrections = result.get("corrections", [])
        if corrections:
            st.write("**Corrected:**", result.get("corrected_text"))
            st.dataframe(corrections, hide_index=True, alt="Words changed by the correction module")
        else:
            st.caption(f"Correction status: {result.get('correction_status', 'not_run')}")

    emoji_result = result.get("emoji_signals", {})
    with st.container(border=True):
        st.subheader("Emoji context")
        emoji_rows = emoji_result.get("emojis", [])
        if emoji_rows:
            st.dataframe(emoji_rows, hide_index=True, alt="Emoji descriptions and contextual signals")
        else:
            st.caption("No emoji found in this message.")
        if emoji_result.get("text_emoji_disagreement"):
            st.warning("Emoji signals differ from the text sentiment. The text model remains the final sentiment source.",
                       icon=":material/info:")
        st.caption(emoji_result.get("note", "Emoji interpretation is contextual and heuristic."))

    translation = result.get("translation", {})
    with st.container(border=True):
        st.subheader("English translation")
        if translation.get("text"):
            st.write(translation["text"])
            st.caption(f"{translation.get('model') or 'Original English message'} · local translation")
        elif translation.get("status") == "disabled_by_default":
            st.caption("Translation is off. Enable the checkbox and analyze again to request a translation.")
        elif translation.get("status") == "dependencies_missing":
            st.warning("Install model packages with `pip install -r requirements-models.txt`, then restart the app.")
        elif translation.get("status") == "model_unavailable":
            st.warning("The local translation model could not load or run. Check the internet connection for its first download and available memory.")
        elif translation.get("status") == "unsupported_language":
            st.caption("Translation is not configured for the detected language.")
        else:
            st.caption("No translation was returned.")

    keywords = result.get("keywords", [])
    aspects = result.get("aspects", [])
    col_a, col_b = st.columns(2)
    with col_a, st.container(border=True):
        st.subheader("Extracted keywords")
        st.write(", ".join(item.get("term", "") for item in keywords) or "No keywords extracted.")
    with col_b, st.container(border=True):
        st.subheader("Aspect signals")
        if aspects:
            st.dataframe(aspects, hide_index=True, alt="Aspect term and sentiment predictions")
        else:
            st.caption("No supported aspect terms were found.")
        st.caption("Supervised restaurant-domain ABSA is available for English and Hindi when its optional artifacts are trained. Other languages show the exploratory lexical baseline.")

    emotions = result.get("emotions", {})
    st.subheader("Emotion signals")
    if emotions.get("predictions"):
        st.write(", ".join(item["label"] for item in emotions["predictions"]))
    else:
        st.caption(emotions.get("note", "No emotion model is configured for this language."))

    complaint = result.get("complaint_analysis", {})
    st.subheader("Complaint and urgency signals")
    st.write(f"Urgency: **{complaint.get('urgency', 'unavailable')}**")
    st.write(", ".join(item["category"] for item in complaint.get("categories", [])) or "No supported complaint phrase matched.")
    st.caption(complaint.get("note", "Rule-based signals only; review matched phrases."))
