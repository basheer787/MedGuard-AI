"""Compare multilingual char-TF-IDF and MiniLM embeddings on MARC reviews."""

from __future__ import annotations

import argparse
import json
import platform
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


MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
LABELS = ["negative", "neutral", "positive"]
LANGUAGE_NAMES = {"en": "English", "de": "German", "es": "Spanish",
                  "fr": "French", "ja": "Japanese", "zh": "Chinese"}


def metrics(actual, predicted) -> dict:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_precision": float(precision_score(actual, predicted, labels=LABELS,
                                                    average="macro", zero_division=0)),
        "macro_recall": float(recall_score(actual, predicted, labels=LABELS,
                                              average="macro", zero_division=0)),
        "macro_f1": float(f1_score(actual, predicted, labels=LABELS,
                                     average="macro", zero_division=0)),
        "classification_report": classification_report(actual, predicted, labels=LABELS,
            output_dict=True, zero_division=0),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
        "support": int(len(actual)),
    }


def embed(texts: list[str], batch_size: int, max_length: int) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    # Prefer an already cached, pinned snapshot. Passing its local path also
    # avoids an unnecessary Hub metadata request in offline/limited networks.
    try:
        model_path = snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                                      local_files_only=True)
    except LocalEntryNotFoundError:
        model_path = snapshot_download(MODEL_ID, revision=MODEL_REVISION)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = AutoModel.from_pretrained(model_path, local_files_only=True).to(device)
    encoder.eval()
    output = []
    for start in range(0, len(texts), batch_size):
        batch_text = texts[start:start + batch_size]
        while True:
            batch = tokenizer(batch_text, padding=True, truncation=True, max_length=max_length,
                              return_tensors="pt")
            batch = {key: value.to(device) for key, value in batch.items()}
            try:
                with torch.inference_mode():
                    hidden = encoder(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                output.append(pooled.cpu().numpy())
                break
            except RuntimeError as exc:
                if device.type == "cuda" and "out of memory" in str(exc).lower() and len(batch_text) > 1:
                    batch_text = batch_text[:max(1, len(batch_text) // 2)]
                    batch_size = max(1, min(batch_size, len(batch_text)))
                    torch.cuda.empty_cache()
                else:
                    raise
        if (start // max(batch_size, 1)) % 100 == 0:
            print(f"Embedded {min(start + len(batch_text), len(texts)):,}/{len(texts):,}", flush=True)
    return np.concatenate(output, axis=0)


def compare(csv_path: Path, output_dir: Path, artifact_dir: Path,
            max_length: int = 128, batch_size: int = 32) -> dict:
    frame = pd.read_csv(csv_path).dropna(subset=["text", "label", "language", "split"])
    frame["text"] = frame["text"].astype(str).str.strip()
    frame = frame[frame["text"].ne("")].reset_index(drop=True)
    if frame["text"].duplicated().any():
        raise ValueError("Exact duplicate review text found; resolve before evaluation to avoid leakage.")
    if set(frame["split"].astype(str).unique()) != {"train", "validation", "test"}:
        raise ValueError("Dataset must contain train, validation, and test rows.")
    if set(frame["label"].astype(str).unique()) != set(LABELS):
        raise ValueError(f"Expected sentiment labels: {LABELS}")

    parts = {name: frame[frame["split"].eq(name)].reset_index(drop=True)
             for name in ("train", "validation", "test")}
    train, validation, test = parts["train"], parts["validation"], parts["test"]
    x_train, y_train = train["text"].tolist(), train["label"].tolist()
    x_validation, y_validation = validation["text"].tolist(), validation["label"].tolist()
    x_test, y_test = test["text"].tolist(), test["label"].tolist()
    if not set(LABELS).issubset(set(y_train)):
        raise ValueError("Every sentiment class must occur in training data.")

    print("Training multilingual character TF-IDF baseline…", flush=True)
    classical = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                                max_features=150_000, sublinear_tf=True,
                                strip_accents="unicode", dtype=np.float32)
    x_train_tfidf = classical.fit_transform(x_train)
    classical_head = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    classical_head.fit(x_train_tfidf, y_train)
    val_baseline = classical_head.predict(classical.transform(x_validation))
    test_baseline = classical_head.predict(classical.transform(x_test))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = artifact_dir / "sentiment_review_baseline.joblib"
    joblib.dump({"vectorizer": classical, "classifier": classical_head,
                 "model_name": "multilingual_character_tfidf_logistic_regression"}, baseline_path)

    print("Encoding train/validation/test text with multilingual MiniLM…", flush=True)
    all_texts = x_train + x_validation + x_test
    embeddings = embed(all_texts, batch_size, max_length)
    n_train, n_validation = len(train), len(validation)
    emb_train = embeddings[:n_train]
    emb_val = embeddings[n_train:n_train + n_validation]
    emb_test = embeddings[n_train + n_validation:]
    modern_head = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42)
    modern_head.fit(emb_train, y_train)
    val_modern = modern_head.predict(emb_val)
    test_modern = modern_head.predict(emb_test)
    bundle_path = artifact_dir / "sentiment_review_embeddings.joblib"
    joblib.dump({"classifier": modern_head,
                 "model_name": "marc_multilingual_minilm_embeddings_logistic_regression",
                 "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
                 "embedding_method": "attention-mask mean pooling; L2 normalized",
                 "max_length": max_length, "classes": LABELS,
                 "training_data": "MARC multilingual Amazon customer reviews",
                 "text_field": "review_body"}, bundle_path)

    model_results = []
    for name, val_pred, test_pred, estimator in (
        ("Character TF-IDF + Logistic Regression", val_baseline, test_baseline,
         "multilingual_character_tfidf_logistic_regression"),
        ("Frozen multilingual MiniLM embeddings + Logistic Regression", val_modern,
         test_modern, "marc_multilingual_minilm_embeddings_logistic_regression"),
    ):
        per_language = {}
        errors = []
        for code in sorted(test["language"].astype(str).unique()):
            mask = test["language"].astype(str).to_numpy() == code
            per_language[code] = metrics(np.asarray(y_test)[mask], np.asarray(test_pred)[mask])
        # Keep up to five distinct error types, with language represented in
        # the uniqueness key. This gives useful error analysis even for a
        # two-language subset instead of limiting the report to one error per
        # language.
        seen_error_types = set()
        for i, (text, actual, predicted) in enumerate(zip(x_test, y_test, test_pred)):
            if actual == predicted:
                continue
            code = str(test.iloc[i]["language"])
            error_type = (code, str(actual), str(predicted))
            if error_type in seen_error_types:
                continue
            seen_error_types.add(error_type)
            errors.append({"language": code, "language_name": LANGUAGE_NAMES.get(code, code),
                           "stars": int(test.iloc[i]["stars"]), "gold": actual,
                           "prediction": str(predicted), "text": text[:600]})
            if len(errors) == 5:
                break
        model_results.append({"name": name, "model_key": estimator,
                              "validation": metrics(y_validation, val_pred),
                              "test": metrics(y_test, test_pred),
                              "per_language_test": per_language,
                              "test_errors": errors})

    report = {
        "dataset_id": "amazon_reviews_multi",
        "dataset_source": "Kingpandaaaa/amazon_reviews_multi (data-file mirror of MARC)",
        "upstream_corpus": "The Multilingual Amazon Reviews Corpus (MARC), Keung et al., EMNLP 2020",
        "source_url": "https://www.amazon.science/publications/the-multilingual-amazon-reviews-corpus",
        "label_definition": {"negative": "1–2 stars", "neutral": "3 stars", "positive": "4–5 stars"},
        "text_field": "review_body only; title/category are excluded to match custom text input",
        "split_sizes": {name: len(part) for name, part in parts.items()},
        "language_names": {code: LANGUAGE_NAMES.get(code, code)
                           for code in sorted(test["language"].astype(str).unique())},
        "per_language_split_sizes": {
            split: {code: int(part["language"].eq(code).sum())
                    for code in sorted(part["language"].astype(str).unique())}
            for split, part in parts.items()},
        "sample_note": "Each split is sampled uniformly within the official 1–5 star buckets using the recorded manifest seed. The official split assignment is preserved.",
        "star_class_distribution": {
            split: {str(star): int(count) for star, count in part["stars"].value_counts().sort_index().items()}
            for split, part in parts.items()},
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "transformer_license": "Apache-2.0 according to the upstream MiniLM model card; re-check before redistribution.",
        "artifacts": {"tfidf": baseline_path.name, "minilm": bundle_path.name},
        "seed": 42,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "software_versions": {"python": platform.python_version(), "pandas": pd.__version__,
                              "scikit_learn": sklearn.__version__, "torch": torch.__version__,
                              "transformers": transformers.__version__},
        "models": model_results,
        "evaluation_note": "These are held-out customer-review results for the selected MARC languages and sample. They do not establish performance on Hindi, Telugu, Malayalam, code-mixed text, or other review sources.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "review_model_comparison.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"device": report["device"], "split_sizes": report["split_sizes"],
                      "models": [{"name": row["name"], "validation": row["validation"],
                                  "test": row["test"], "per_language_test": row["per_language_test"]}
                                 for row in model_results]}, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path,
                        nargs="?", default=Path("datasets/processed/customer_reviews_multilingual.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()
    compare(args.csv, args.output_dir, args.artifact_dir, args.max_length, args.batch_size)


if __name__ == "__main__":
    main()
