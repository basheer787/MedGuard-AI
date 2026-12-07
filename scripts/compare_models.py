"""Compare TF-IDF with frozen multilingual transformer embeddings.

Both classifiers are trained on the official train split and scored once on
the same validation and untouched test splits. The transformer is a pretrained
sentence-embedding model; the sentiment classifier on top is trained here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.pipeline import Pipeline

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


def _metrics(y_true: pd.Series, predictions: np.ndarray, labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_precision": float(precision_score(y_true, predictions, labels=labels,
                                                   average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, predictions, labels=labels,
                                             average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, predictions, labels=labels,
                                     average="macro", zero_division=0)),
        "classification_report": classification_report(y_true, predictions, labels=labels,
            output_dict=True, zero_division=0),
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=labels).tolist(),
    }


def _embed(texts: list[str], model_id: str, model_revision: str,
           batch_size: int, max_length: int) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_revision)
    model = AutoModel.from_pretrained(model_id, revision=model_revision).to(device)
    model.eval()
    vectors = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt")
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.inference_mode():
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        vectors.append(pooled.cpu().numpy())
    return np.concatenate(vectors, axis=0)


def compare(csv_path: Path, *, text_column: str = "text", label_column: str = "label",
            split_column: str = "split", language_column: str = "language",
            output_dir: Path = Path("reports"), cache_dir: Path = Path("artifacts"),
            model_id: str = MODEL_ID, model_revision: str = MODEL_REVISION,
            batch_size: int = 24, max_length: int = 128) -> dict:
    frame = pd.read_csv(csv_path)
    required = {text_column, label_column, split_column, language_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    frame = frame.dropna(subset=[text_column, label_column, split_column, language_column]).copy()
    frame[text_column] = frame[text_column].astype(str).str.strip()
    frame = frame[frame[text_column] != ""]
    if frame[text_column].duplicated().any():
        raise ValueError("Duplicate texts exist across dataset rows; audit and resolve before comparing models.")
    if set(frame[split_column].astype(str).unique()) != {"train", "validation", "test"}:
        raise ValueError("Expected exactly train, validation, and test splits.")

    partitions = {name: frame[frame[split_column] == name].reset_index(drop=True)
                  for name in ("train", "validation", "test")}
    train, validation, test = (partitions[name] for name in ("train", "validation", "test"))
    x_train, y_train = train[text_column], train[label_column].astype(str)
    x_validation, y_validation = validation[text_column], validation[label_column].astype(str)
    x_test, y_test = test[text_column], test[label_column].astype(str)
    labels = sorted(y_train.unique().tolist())
    if set(labels) != set(frame[label_column].astype(str).unique()):
        raise ValueError("A class is missing from the train split.")

    classical = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000,
                                  strip_accents="unicode", sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    classical.fit(x_train, y_train)
    classical_validation = classical.predict(x_validation)
    classical_test = classical.predict(x_test)

    texts = pd.concat([x_train, x_validation, x_test], ignore_index=True).tolist()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "multilingual_minilm_embeddings.npz"
    cache_key_path = cache_dir / "multilingual_minilm_embeddings.meta.json"
    expected_meta = {"model_id": model_id, "model_revision": model_revision,
                     "texts": len(texts), "max_length": max_length,
                     "dataset": csv_path.name, "dataset_bytes": csv_path.stat().st_size}
    if cache_path.exists() and cache_key_path.exists():
        cached_meta = json.loads(cache_key_path.read_text(encoding="utf-8"))
        embeddings = np.load(cache_path)["embeddings"] if cached_meta == expected_meta else None
    else:
        embeddings = None
    if embeddings is None:
        embeddings = _embed(texts, model_id, model_revision, batch_size, max_length)
        np.savez_compressed(cache_path, embeddings=embeddings)
        cache_key_path.write_text(json.dumps(expected_meta, indent=2), encoding="utf-8")

    offsets = {"train": (0, len(train)),
               "validation": (len(train), len(train) + len(validation)),
               "test": (len(train) + len(validation), len(texts))}
    train_x = embeddings[slice(*offsets["train"])]
    val_x = embeddings[slice(*offsets["validation"])]
    test_x = embeddings[slice(*offsets["test"])]
    embedding_classifier = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)
    embedding_classifier.fit(train_x, y_train)
    embedding_validation = embedding_classifier.predict(val_x)
    embedding_test = embedding_classifier.predict(test_x)
    cache_dir.mkdir(parents=True, exist_ok=True)
    inference_bundle_path = cache_dir / "sentiment_embeddings.joblib"
    joblib.dump({"classifier": embedding_classifier, "model_name": "multilingual_minilm_embeddings_logistic_regression",
                 "model_id": model_id, "model_revision": model_revision,
                 "embedding_method": "attention-mask mean pooling; L2 normalized",
                 "max_length": max_length, "classes": labels}, inference_bundle_path)

    results = []
    predictions = {"TF-IDF + Logistic Regression": (classical_validation, classical_test),
                   "Multilingual MiniLM embeddings + Logistic Regression": (embedding_validation, embedding_test)}
    for name, (val_pred, test_pred) in predictions.items():
        per_language = {}
        for language in sorted(test[language_column].astype(str).unique()):
            mask = test[language_column].astype(str).to_numpy() == language
            per_language[language] = _metrics(y_test[mask], test_pred[mask], labels)
        error_examples = []
        for position, (text, actual, predicted) in enumerate(zip(x_test, y_test, test_pred)):
            if actual != predicted and len(error_examples) < 5:
                error_examples.append({"test_position": position, "text": str(text)[:600],
                                       "gold": str(actual), "prediction": str(predicted)})
        results.append({
            "name": name,
            "validation": _metrics(y_validation, val_pred, labels),
            "test": _metrics(y_test, test_pred, labels),
            "per_language_test": per_language,
            "test_errors": error_examples,
        })

    report = {
        "dataset": str(csv_path), "split_sizes": {name: len(part) for name, part in partitions.items()},
        "split_column": split_column, "model_id": model_id, "model_revision": model_revision,
        "inference_bundle": str(inference_bundle_path),
        "transformer_license": "Apache-2.0 (upstream model card; re-check before redistribution)",
        "embedding_method": "Frozen transformer last-layer attention-mask mean pooling, L2 normalized; logistic regression trained on train split.",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "software_versions": {"python": __import__("platform").python_version(),
                              "pandas": pd.__version__, "numpy": np.__version__,
                              "scikit_learn": sklearn.__version__, "torch": torch.__version__,
                              "transformers": transformers.__version__},
        "seed": 42,
        "models": results,
        "comparison_note": "Both sentiment classifiers use the same official train/validation/test partitions. The transformer is a pretrained multilingual sentence-embedding model, not a fine-tuned sentiment checkpoint. Validation/test data are excluded from fitting; this benchmark remains tweet-domain data.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "model_comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"device": report["device"], "split_sizes": report["split_sizes"],
                      "models": [{"name": item["name"], "validation": item["validation"], "test": item["test"]}
                                 for item in results]}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--split-column", default="split")
    parser.add_argument("--language-column", default="language")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    compare(args.csv, text_column=args.text_column, label_column=args.label_column,
            split_column=args.split_column, language_column=args.language_column,
            output_dir=args.output_dir, cache_dir=args.cache_dir, model_id=args.model_id,
            model_revision=args.model_revision,
            batch_size=args.batch_size, max_length=args.max_length)


if __name__ == "__main__":
    main()
