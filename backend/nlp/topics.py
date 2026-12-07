"""Batch topic discovery baseline backed by TF-IDF and KMeans."""

from __future__ import annotations


def discover_topics(texts: list[str], n_topics: int = 5) -> list[dict]:
    cleaned = [text for text in texts if isinstance(text, str) and text.strip()]
    if len(cleaned) < 3:
        return []
    try:
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as exc:
        raise RuntimeError("Install scikit-learn to discover topics") from exc
    k = max(2, min(int(n_topics), len(cleaned) - 1))
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, stop_words="english")
    matrix = vectorizer.fit_transform(cleaned)
    if matrix.shape[1] == 0:
        return []
    estimator = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = estimator.fit_predict(matrix)
    terms = vectorizer.get_feature_names_out()
    result = []
    for topic_id in range(k):
        members = [i for i, label in enumerate(labels) if label == topic_id]
        centroid = estimator.cluster_centers_[topic_id]
        top = [str(terms[i]) for i in centroid.argsort()[::-1][:6] if centroid[i] > 0]
        result.append({"topic_id": topic_id, "label": ", ".join(top[:3]) or "Unlabeled cluster",
                       "keywords": top, "count": len(members), "indices": members})
    return result
