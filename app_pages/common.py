"""Shared, cached data helpers for Streamlit pages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backend.database.repository import list_feedback


@st.cache_data(ttl=5, max_entries=4)
def load_feedback() -> pd.DataFrame:
    """Load recent analyzed records from the local SQLite store."""
    rows = list_feedback(limit=1000)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["created_at"] = pd.to_datetime(frame["created_at"], errors="coerce")
        frame["language"] = frame["detected_language"].fillna("unknown")
        frame["sentiment"] = frame["sentiment"].fillna("unavailable")
    return frame


def refresh_feedback() -> None:
    load_feedback.clear()


def filtered_feedback(frame: pd.DataFrame) -> pd.DataFrame:
    """Render shared sidebar filters and apply them to a feedback frame."""
    if frame.empty:
        return frame
    st.sidebar.subheader("Dashboard filters")
    products = sorted(value for value in frame["product"].dropna().unique() if str(value).strip())
    selected_products = st.sidebar.multiselect("Products", products, default=products)
    min_day = frame["created_at"].min().date()
    max_day = frame["created_at"].max().date()
    chosen = st.sidebar.date_input("Analyzed date range", value=(min_day, max_day))
    result = frame[frame["product"].isin(selected_products)] if products else frame
    if len(chosen) == 2:
        start, end = chosen
        days = result["created_at"].dt.date
        result = result[(days >= start) & (days <= end)]
    return result


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def model_label(value: object) -> str:
    model = str(value or "")
    if "minilm" in model.lower():
        return "MiniLM"
    if "tfidf" in model.lower():
        return "TF-IDF"
    return "Earlier / unknown"
