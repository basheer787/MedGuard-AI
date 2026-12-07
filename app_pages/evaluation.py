"""Held-out model metrics, comparison, and error inspection."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
review_path = ROOT / "reports" / "review_model_comparison.json"
comparison_path = ROOT / "reports" / "model_comparison.json"

st.title("Model evaluation")
st.caption("Held-out multilingual review results, model comparison, and concrete failure examples.")

if review_path.exists():
    report = json.loads(review_path.read_text(encoding="utf-8"))
    model_rows = report.get("models", [])
    language_names = report.get("language_names", {})
    evaluated_languages = ", ".join(language_names.values()) or "the languages listed in the report"
    st.warning(
        f"This sampled MARC review evaluation covers {evaluated_languages} only. "
        "Scores do not validate other languages or review sources.",
        title="Customer-review benchmark",
        icon=":material/science:",
    )
    st.caption("Labels: 1–2 stars = negative · 3 stars = neutral · 4–5 stars = positive. "
               "Input features are review body only.")

    if model_rows:
        improved = next((row for row in model_rows if "MiniLM" in row.get("name", "")), model_rows[-1])
        test = improved.get("test", {})
        cols = st.columns(4)
        for col, label, key in zip(cols, ("Accuracy", "Macro precision", "Macro recall", "Macro F1"),
                                   ("accuracy", "macro_precision", "macro_recall", "macro_f1")):
            col.metric(label, f"{test[key]:.1%}" if key in test else "—", border=True)
        support = test.get("support")
        support_label = f"{support:,}" if isinstance(support, int) else "—"
        st.caption(f"Improved model shown: {improved.get('name')} · Held-out n={support_label}")

        st.subheader("Baseline vs. multilingual model")
        comparison_rows = []
        for model in model_rows:
            validation, held_out = model.get("validation", {}), model.get("test", {})
            comparison_rows.append({
                "Model": model.get("name", "Unknown"),
                "Validation accuracy": f"{validation['accuracy']:.1%}" if "accuracy" in validation else "—",
                "Validation macro F1": f"{validation['macro_f1']:.1%}" if "macro_f1" in validation else "—",
                "Test accuracy": f"{held_out['accuracy']:.1%}" if "accuracy" in held_out else "—",
                "Test macro F1": f"{held_out['macro_f1']:.1%}" if "macro_f1" in held_out else "—",
            })
        st.dataframe(pd.DataFrame(comparison_rows), hide_index=True,
                     alt="Customer review benchmark comparison for classical and multilingual models")

        st.subheader("Per-language held-out results")
        per_language = improved.get("per_language_test", {})
        language_rows = [{"Language": report.get("language_names", {}).get(code, code),
                          "Accuracy": values.get("accuracy"), "Macro F1": values.get("macro_f1"),
                          "Support": values.get("support")}
                         for code, values in per_language.items()]
        if language_rows:
            display = pd.DataFrame(language_rows)
            display["Accuracy"] = display["Accuracy"].map(lambda value: f"{value:.1%}")
            display["Macro F1"] = display["Macro F1"].map(lambda value: f"{value:.1%}")
            st.dataframe(display, hide_index=True, alt="Held-out customer review metrics by language")

        st.subheader("Confusion matrix")
        matrix = test.get("confusion_matrix", [])
        labels = test.get("confusion_matrix_labels", [])
        if matrix and labels:
            st.dataframe(pd.DataFrame(matrix, index=[f"Actual {x}" for x in labels],
                                      columns=[f"Predicted {x}" for x in labels]),
                         alt="MiniLM review sentiment confusion matrix; rows are actual labels")

        st.subheader("Held-out error examples")
        errors = improved.get("test_errors", [])
        if errors:
            for error in errors:
                st.markdown(f"**{error.get('language_name', error.get('language'))} · "
                            f"{error.get('stars')} stars · {error.get('gold')} → "
                            f"{error.get('prediction')}**")
                st.write(error.get("text", ""))
        else:
            st.info("No error examples were saved in this report.")

    st.info(report.get("evaluation_note", "Metrics apply only to this held-out review sample."),
            icon=":material/info:")
    st.caption(f"Sample sizes: {report.get('split_sizes', {})}. Source corpus: "
               f"[MARC paper and dataset details]({report.get('source_url')}). Follow the source terms; "
               "the corpus is for research/non-commercial use.")
else:
    st.warning("Customer-review benchmark results have not been generated yet.", icon=":material/science:")
    st.markdown("Download the official MARC splits and train/evaluate using the commands in `README.md`. "
                "Until then, the score below is the earlier social-media benchmark, not customer-review accuracy.")

    old_path = ROOT / "reports" / "baseline_metrics.json"
    if old_path.exists():
        baseline = json.loads(old_path.read_text(encoding="utf-8"))
        test = baseline.get("test", {})
        cols = st.columns(4)
        for col, label, key in zip(cols, ("Accuracy", "Macro precision", "Macro recall", "Macro F1"),
                                   ("accuracy", "macro_precision", "macro_recall", "macro_f1")):
            col.metric(label, f"{test[key]:.1%}" if key in test else "—", border=True)
        st.caption("Earlier tweet benchmark · English, Hindi, and Spanish")

if comparison_path.exists():
    with st.expander("Earlier tweet-domain model comparison"):
        old_comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        rows = []
        for model in old_comparison.get("models", []):
            val, held_out = model.get("validation", {}), model.get("test", {})
            rows.append({"Model": model.get("name"),
                         "Validation accuracy": f"{val['accuracy']:.1%}" if "accuracy" in val else "—",
                         "Validation macro F1": f"{val['macro_f1']:.1%}" if "macro_f1" in val else "—",
                         "Test accuracy": f"{held_out['accuracy']:.1%}" if "accuracy" in held_out else "—",
                         "Test macro F1": f"{held_out['macro_f1']:.1%}" if "macro_f1" in held_out else "—"})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         alt="Historical tweet-domain baseline and MiniLM metrics")
