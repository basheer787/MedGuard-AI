"""Setup notes, local architecture, and model/data caveats."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.database.repository import list_feedback, save, update_by_source_id
from backend.services.analyzer import analyze_feedback
from app_pages.common import refresh_feedback

ROOT = Path(__file__).resolve().parents[1]
st.title("Project and setup")
st.caption("A local academic prototype with optional hosted database and RAG provider configuration.")

with st.container(border=True):
    st.subheader("Local components")
    st.markdown("""
    - **Interface:** Streamlit, running on your computer.
    - **NLP:** Python preprocessing, script-based language detection, best-available sentiment inference, and keyword/aspect/topic baselines.
    - **Sentiment models:** MiniLM embeddings + Logistic Regression are used when the optional packages and trained bundle are available; otherwise the app falls back to TF-IDF + Logistic Regression.
    - **Storage:** SQLite, created automatically at `data/feedback.sqlite3`.
    - **Translation:** Optional local Helsinki-NLP OPUS-MT multilingual-to-English model. Its weights download the first time it is used; no API key is required.
    """)
    st.caption("MiniLM model weights may download from Hugging Face on first inference. Core analysis uses no API key; optional Gemini RAG generation uses GEMINI_API_KEY when configured.")
    packages_present = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers", "sentencepiece"))
    st.metric("Optional translation packages", "Installed" if packages_present else "Not installed", border=True)
    if not packages_present:
        st.code(".\\.venv\\Scripts\\python.exe -m pip install -r requirements-models.txt", language="powershell")

with st.container(border=True):
    st.subheader("Recent inference monitoring")
    records = list_feedback(limit=1000)
    traced = [row.get("analysis_metadata", {}) for row in records
              if row.get("analysis_metadata", {}).get("trace_version")]
    latencies = sorted(float(item.get("latency_ms", 0)) for item in traced
                       if item.get("latency_ms") is not None)
    p50 = latencies[max(0, (len(latencies) + 1) // 2 - 1)] if latencies else None
    p95 = latencies[max(0, int(len(latencies) * .95 + .9999) - 1)] if latencies else None
    metrics = st.columns(4)
    metrics[0].metric("Traced analyses", f"{len(traced)} / {len(records)}")
    metrics[1].metric("Mean latency", f"{sum(latencies) / len(latencies):.1f} ms" if latencies else "—")
    metrics[2].metric("p95 latency", f"{p95:.1f} ms" if p95 is not None else "—")
    metrics[3].metric("Fallback records", str(sum(bool(item.get("fallback_used")) for item in traced)))
    st.caption("Aggregates the latest 1,000 saved analyses; no feedback text is included. Historical rows without a model trace are excluded.")

with st.container(border=True):
    st.subheader("Refresh synthetic demo predictions")
    st.caption("Re-run only the included SYN demo messages with the best available sentiment model. Existing timestamps and custom feedback are preserved.")
    if st.button("Refresh sample predictions", type="primary", icon=":material/refresh:"):
        sample = pd.read_csv(ROOT / "data" / "sample_feedback.csv").fillna("")
        updated = 0
        added = 0
        failures = []
        for row in sample.to_dict(orient="records"):
            try:
                result = analyze_feedback(
                    str(row["feedback_text"]), language_override=str(row.get("language") or "") or None,
                    product=str(row.get("product") or "") or None,
                    source_id=str(row.get("feedback_id") or "") or None,
                )
                count = update_by_source_id(result)
                updated += count
                if count == 0:
                    save(result)
                    added += 1
            except (ValueError, RuntimeError, TypeError) as exc:
                failures.append(f"{row.get('feedback_id', 'row')}: {exc}")
        refresh_feedback()
        if failures:
            st.warning(f"Refreshed {updated} existing rows and added {added}. {len(failures)} row(s) need review: {'; '.join(failures)}")
        else:
            st.success(f"Updated {updated} saved demo rows and added {added} missing sample rows.")

with st.container(border=True):
    st.subheader("Known research limitations")
    st.markdown("""
    - Sentiment is evaluated separately on English, Hindi, and Spanish tweets and English, German, Spanish, French, Japanese, and Chinese MARC reviews. Star-derived review labels are proxies, not human sentiment annotations.
    - MARC does not cover Hindi, Telugu, or Malayalam; sentiment quality for those customer-review languages is not established.
    - Language detection supports more languages than the sentiment benchmark. Identification support does not validate sentiment quality.
    - Translation quality has no BLEU/chrF score because there are no human reference translations.
    - Aspect polarity features explain model contributions, not causes. Embedding sentiment predictions have no token attribution configured.
    - Aspect signals and topic clusters are exploratory and need human review.
    - Translation has not been scored against human reference translations; inspect outputs before interpreting them.
    """)

st.subheader("Run command")
st.code(".\\.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py", language="powershell")
st.caption("Keep the terminal open while using the app. The default address is http://localhost:8501.")
