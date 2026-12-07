"""Train and evaluate a TF-IDF + Logistic Regression sentiment baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import joblib


def train(csv_path: Path, text_column: str, label_column: str, output_dir: Path,
          test_size: float = 0.2, validation_size: float = 0.1,
          split_column: str | None = None, language_column: str | None = None) -> dict:
    data = pd.read_csv(csv_path)
    missing = {text_column, label_column}.difference(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    columns = [text_column, label_column] + ([split_column] if split_column else [])
    if language_column and language_column not in columns:
        columns.append(language_column)
    data = data[columns].dropna()
    data[text_column] = data[text_column].astype(str).str.strip()
    data = data[data[text_column] != ""]
    # Remove exact duplicates across the full corpus before making any split.
    data = data.drop_duplicates(subset=[text_column], keep="first")
    if data[label_column].nunique() < 2:
        raise ValueError("At least two sentiment labels are required")
    y = data[label_column].astype(str)
    if split_column:
        expected = {"train", "validation", "test"}
        observed = set(data[split_column].astype(str).unique())
        if not expected.issubset(observed):
            raise ValueError(f"Expected split values {sorted(expected)}; found {sorted(observed)}")
        train_data = data[data[split_column] == "train"]
        val_data = data[data[split_column] == "validation"]
        test_data = data[data[split_column] == "test"]
        # Verify no identical feedback crosses the official splits.
        sets = [set(group[text_column]) for group in (train_data, val_data, test_data)]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("Duplicate text found across official splits")
        X_train, y_train = train_data[text_column], train_data[label_column].astype(str)
        X_val, y_val = val_data[text_column], val_data[label_column].astype(str)
        X_test, y_test = test_data[text_column], test_data[label_column].astype(str)
        test_languages = test_data[language_column].astype(str) if language_column else None
        split_strategy = f"official {split_column} field; seed not used for split"
    else:
        X, y = data[text_column], y
        X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=test_size,
            random_state=42, stratify=y)
        relative_val_size = validation_size / (1.0 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=relative_val_size,
            random_state=42, stratify=y_dev)
        test_languages = data.loc[X_test.index, language_column].astype(str) if language_column else None
        split_strategy = "stratified random 70/10/20; seed 42"
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000,
                                  strip_accents="unicode", sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    val_pred = pipeline.predict(X_val)
    test_pred = pipeline.predict(X_test)
    labels = sorted(y.unique())

    def metrics(y_true, y_pred) -> dict:
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "classification_report": classification_report(y_true, y_pred, labels=labels,
                output_dict=True, zero_division=0),
            "confusion_matrix_labels": labels,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {"model": pipeline, "model_name": "tfidf_logistic_regression",
              "text_column": text_column, "label_column": label_column,
              "classes": labels, "seed": 42}
    joblib.dump(bundle, output_dir / "sentiment_baseline.joblib")
    error_rows = []
    for index, (text, actual, predicted) in enumerate(zip(X_test.tolist(), y_test.tolist(), test_pred.tolist())):
        if actual != predicted and len(error_rows) < 5:
            error_rows.append({"test_position": index, "text": text[:600],
                               "gold": actual, "prediction": predicted})
    report = {
        "dataset": csv_path.name,
        "rows_after_cleaning": int(len(data)),
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "split_strategy": split_strategy,
        "train_label_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "validation": metrics(y_val, val_pred),
        "test": metrics(y_test, test_pred),
        "per_language_test": ({str(language): metrics(y_test[test_languages == language],
            pd.Series(test_pred, index=y_test.index)[test_languages == language])
            for language in sorted(test_languages.unique())} if test_languages is not None else None),
        "test_errors": error_rows,
        "error_note": "Examples are actual held-out predictions. Empty list means no errors among exported examples or no errors.",
    }
    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "dataset": report["dataset"],
        "model": "TF-IDF word/bigram + balanced Logistic Regression",
        "split_sizes": report["split_sizes"],
        "validation": {key: report["validation"][key] for key in
                       ("accuracy", "macro_precision", "macro_recall", "macro_f1")},
        "test": {key: report["test"][key] for key in
                 ("accuracy", "macro_precision", "macro_recall", "macro_f1", "confusion_matrix_labels", "confusion_matrix")},
        "per_language_test": {
            language: {
                "accuracy": values["accuracy"],
                "macro_f1": values["macro_f1"],
                "support": int(values["classification_report"]["macro avg"]["support"]),
            }
            for language, values in (report["per_language_test"] or {}).items()
        },
        "evaluation_note": "Metrics are measured on the declared held-out split. Read docs/evaluation.md for data scope and error analysis.",
    }
    summary_path = Path("reports/baseline_metrics.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--text-column", default="feedback_text")
    parser.add_argument("--label-column", default="sentiment")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.1)
    parser.add_argument("--split-column", default=None,
                        help="Use an existing train/validation/test column instead of random splitting")
    parser.add_argument("--language-column", default=None,
                        help="Optional language column for per-language test metrics")
    args = parser.parse_args()
    train(args.csv, args.text_column, args.label_column, args.output_dir,
          args.test_size, args.validation_size, args.split_column, args.language_column)


if __name__ == "__main__":
    main()
