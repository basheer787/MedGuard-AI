"""Streamlit entry point for the multilingual customer feedback prototype."""

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Customer Feedback Intelligence",
    page_icon=":material/insights:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "project_root" not in st.session_state:
    st.session_state.project_root = str(ROOT)

with st.sidebar:
    st.markdown("## :material/insights: Feedback intelligence")
    st.caption("Multilingual Customer Feedback Translator & Analyzer")
    st.divider()
    st.caption("Academic prototype · multilingual customer review analysis.")

navigation = st.navigation(
    {
        "Workspace": [
            st.Page("app_pages/overview.py", title="Dashboard", icon=":material/dashboard:",
                    help="Review analyzed feedback, sentiment mix, and exploratory topics."),
            st.Page("app_pages/analyze.py", title="Analyze feedback", icon=":material/translate:",
                    help="Analyze one message for language, sentiment, aspects, and optional translation."),
            st.Page("app_pages/batch.py", title="Bulk CSV", icon=":material/upload_file:",
                    help="Analyze a CSV locally, inspect row results, and download the analysis."),
            st.Page("app_pages/explorer.py", title="Feedback explorer", icon=":material/search:",
                    help="Search and filter locally stored feedback analyses."),
        ],
        "Research": [
            st.Page("app_pages/evaluation.py", title="Model evaluation", icon=":material/query_stats:",
                    help="Inspect held-out benchmark metrics, model comparison, and limitations."),
            st.Page("app_pages/project.py", title="Project and setup", icon=":material/settings:",
                    help="Review local setup, models, data sources, and research limitations."),
        ],
    },
    position="sidebar",
)

navigation.run()
