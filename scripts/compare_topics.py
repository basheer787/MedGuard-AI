"""Optional same-sample K-Means / BERTopic exploratory comparison."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from umap import UMAP

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/processed/customer_reviews_multilingual.csv"


def diversity(topics: list[list[str]]) -> float:
    flattened = [term for topic in topics for term in topic]
    return round(len(set(flattened)) / max(1, len(flattened)), 4)


def main() -> None:
    try:
        from bertopic import BERTopic
    except ImportError as exc:
        raise SystemExit("Optional BERTopic packages missing. Install requirements-topics.txt first.") from exc
    frame = pd.read_csv(DATASET)
    frame = frame.loc[frame["language"].eq("en") & frame["text"].notna(), "text"]
    docs = frame.sample(n=min(1500, len(frame)), random_state=42).astype(str).tolist()
    if len(docs) < 50:
        raise SystemExit("Need at least 50 English review rows for this exploratory comparison.")

    results = {"sample_size": len(docs), "language": "en", "seed": 42,
               "dataset": "existing MARC customer review sample", "methods": {}}
    start = time.perf_counter()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, stop_words="english",
                                 min_df=2, max_df=0.95)
    matrix = vectorizer.fit_transform(docs)
    estimator = KMeans(n_clusters=8, random_state=42, n_init=10)
    labels = estimator.fit_predict(matrix)
    terms = vectorizer.get_feature_names_out()
    tops = []
    for topic_id, centroid in enumerate(estimator.cluster_centers_):
        tops.append([str(terms[i]) for i in centroid.argsort()[::-1][:10]])
    results["methods"]["tfidf_kmeans"] = {
        "topics": 8, "outlier_rate": 0.0, "topic_diversity_at_10": diversity(tops),
        "seconds": round(time.perf_counter() - start, 2),
        "labels": [", ".join(topic[:5]) for topic in tops],
    }

    start = time.perf_counter()
    embedding_model = os.getenv("TOPIC_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    model_path = Path(embedding_model)
    model_label = (model_path.parent.parent.name.removeprefix("models--").replace("--", "/")
                   if model_path.exists() else embedding_model)
    representation_vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    model = BERTopic(language="english", embedding_model=embedding_model,
                     umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0,
                                     metric="cosine", random_state=42, low_memory=True),
                     vectorizer_model=representation_vectorizer,
                     min_topic_size=20, calculate_probabilities=False,
                     verbose=False)
    bertopic_labels, _ = model.fit_transform(docs)
    topic_info = model.get_topic_info()
    valid_topics = [int(topic_id) for topic_id in topic_info["Topic"].tolist() if int(topic_id) >= 0]
    bertopic_terms = [[str(word) for word, _ in model.get_topic(topic_id)[:10]] for topic_id in valid_topics]
    results["methods"]["bertopic"] = {
        "topics": len(valid_topics),
        "embedding_model": model_label,
        "outlier_rate": round(sum(label == -1 for label in bertopic_labels) / len(bertopic_labels), 4),
        "topic_diversity_at_10": diversity(bertopic_terms),
        "seconds": round(time.perf_counter() - start, 2),
        "labels": [", ".join(topic[:5]) for topic in bertopic_terms],
    }
    results["interpretation"] = (
        "Exploratory intrinsic comparison only: cluster counts, outlier share, representative-term diversity, and runtime. "
        "No human topic labels exist here, so these values do not establish business-topic accuracy."
    )
    out = ROOT / "reports/topic_method_comparison.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
