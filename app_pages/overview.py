"""Customer intelligence dashboard overview."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st

from backend.nlp.topics import discover_topics
from app_pages.common import filtered_feedback, load_feedback, model_label, page_header

records = load_feedback()
data = filtered_feedback(records)
page_header("Customer feedback intelligence", "A unified view of analyzed customer messages, sentiment, languages, and themes.")

if data.empty:
    st.info("No feedback matches these filters yet. Analyze a message or upload the sample CSV to get started.", icon=":material/inbox:")
else:
    total = len(data)
    sentiments = data["sentiment"].value_counts()
    positive = int(sentiments.get("positive", 0))
    negative = int(sentiments.get("negative", 0))
    languages = int(data["language"].nunique())
    with st.container(horizontal=True):
        st.metric("Feedback analyzed", f"{total:,}", border=True)
        st.metric("Negative", f"{negative:,}", border=True)
        st.metric("Positive", f"{positive:,}", border=True)
        st.metric("Languages", f"{languages:,}", border=True)

    topic_rows = []
    if total >= 3:
        try:
            for topic in discover_topics(data["feedback_text"].astype(str).tolist(), n_topics=min(8, max(2, total // 2))):
                members = data.iloc[topic["indices"]]
                labels = members["sentiment"].value_counts()
                topic_rows.append({
                    "topic": topic["label"], "messages": topic["count"],
                    "share": topic["count"] / total,
                    "sentiment": labels.index[0] if len(labels) else "unavailable",
                })
        except (ValueError, RuntimeError):
            topic_rows = []

    left, right = st.columns([0.88, 1.45], gap="medium")
    with left, st.container(border=True):
        st.subheader("Topic usage")
        if topic_rows:
            topics = pd.DataFrame(topic_rows).sort_values("messages", ascending=True).tail(10)
            st.bar_chart(topics, x="topic", y="messages", horizontal=True, alt="Most frequent exploratory feedback themes")
            st.caption("Exploratory TF-IDF clusters; review the message examples before interpreting a theme.")
        else:
            st.caption("Analyze at least three messages to discover themes.")

    with right, st.container(border=True):
        st.subheader("Topic breakdown")
        if topic_rows:
            st.scatter_chart(pd.DataFrame(topic_rows), x="share", y="messages", size="messages", color="sentiment",
                             height=310, alt="Exploratory topic size and sentiment breakdown")
        else:
            st.caption("Theme breakdown appears after at least three messages are analyzed.")

    lower_left, lower_right = st.columns([1, 1], gap="medium")
    with lower_left, st.container(border=True):
        st.subheader("Sentiment mix")
        sentiment_frame = sentiments.rename_axis("Sentiment").reset_index(name="Messages")
        st.bar_chart(sentiment_frame, x="Sentiment", y="Messages", color="#8050bd", alt="Analyzed feedback grouped by predicted sentiment")
    with lower_right, st.container(border=True):
        st.subheader("Feedback trends")
        trend = data.dropna(subset=["created_at"]).assign(day=lambda df: df["created_at"].dt.date)
        if not trend.empty:
            trend_frame = trend.groupby(["day", "sentiment"]).size().unstack(fill_value=0)
            st.line_chart(trend_frame, alt="Daily analyzed feedback counts by predicted sentiment")
            st.caption("Dates are analysis timestamps; source feedback dates are not available in the sample data.")
        else:
            st.caption("No timestamps are available for this selection.")

    with st.container(border=True):
        st.subheader("Recent feedback")
        view = data[["feedback_text", "sentiment", "language", "product", "sentiment_confidence", "sentiment_model", "created_at"]].head(8).copy()
        view["confidence"] = view.pop("sentiment_confidence").map(lambda value: f"{value:.0%}" if pd.notna(value) else "—")
        view["model"] = view.pop("sentiment_model").map(model_label)
        st.dataframe(view.rename(columns={"feedback_text": "Feedback", "sentiment": "Sentiment", "language": "Language", "product": "Product", "created_at": "Analyzed"}), hide_index=True, alt="Latest analyzed feedback records")
