"""Search and filter persisted feedback analyses."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages.common import load_feedback, model_label, page_header

page_header("Feedback explorer", "Search saved messages and filter them by prediction, language, and product.")
data = load_feedback()
if data.empty:
    st.info("No feedback has been saved yet. Use Analyze feedback or Bulk CSV to add records.", icon=":material/inbox:")
else:
    top = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
    query = top[0].text_input("Search feedback", placeholder="Search feedback text or product…")
    sentiments = ["All", *sorted(data["sentiment"].dropna().unique())]
    sentiment = top[1].selectbox("Sentiment", sentiments)
    languages = ["All", *sorted(data["language"].dropna().unique())]
    language = top[2].selectbox("Language", languages)
    products = ["All", *sorted(value for value in data["product"].dropna().unique() if str(value).strip())]
    product = top[3].selectbox("Product", products)
    visible = data.copy()
    if query:
        visible = visible[
            visible["feedback_text"].str.contains(query, case=False, na=False)
            | visible["product"].fillna("").str.contains(query, case=False, na=False)
        ]
    if sentiment != "All":
        visible = visible[visible["sentiment"] == sentiment]
    if language != "All":
        visible = visible[visible["language"] == language]
    if product != "All":
        visible = visible[visible["product"] == product]
    view = visible[["feedback_text", "sentiment", "language", "product", "sentiment_confidence", "sentiment_model", "created_at"]].copy()
    if not view.empty:
        view["sentiment_confidence"] = view["sentiment_confidence"].map(lambda value: f"{value:.0%}" if pd.notna(value) else "—")
    view["sentiment_model"] = view["sentiment_model"].map(model_label)
    st.caption(f"Showing {len(visible):,} of {len(data):,} stored analyses")
    st.dataframe(view.rename(columns={"feedback_text": "Feedback", "sentiment": "Sentiment", "language": "Language", "product": "Product", "sentiment_confidence": "Confidence", "sentiment_model": "Model", "created_at": "Analyzed"}), hide_index=True, alt="Filtered customer feedback analysis records")
    st.download_button("Download filtered records", view.to_csv(index=False).encode("utf-8-sig"),
                       file_name="feedback_records.csv", mime="text/csv", icon=":material/download:")
