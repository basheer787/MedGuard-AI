"""Evidence-based aggregates derived only from saved analysis records."""

from __future__ import annotations

from collections import Counter
from typing import Any


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    sentiment_counts = Counter((row.get("sentiment") or "unavailable") for row in records)
    language_counts = Counter((row.get("detected_language") or "unknown") for row in records)
    negative_rows = [row for row in records if row.get("sentiment") == "negative"]
    negative_aspects = Counter(
        aspect.get("aspect", "unknown")
        for row in negative_rows
        for aspect in row.get("aspects", [])
        if aspect.get("sentiment") in {"negative", "mixed"}
    )
    negative_terms = Counter(
        term.get("term", "")
        for row in negative_rows
        for term in row.get("keywords", [])
        if term.get("term")
    )
    positive_aspects = Counter(
        aspect.get("aspect", "unknown")
        for row in records if row.get("sentiment") == "positive"
        for aspect in row.get("aspects", [])
        if aspect.get("sentiment") == "positive"
    )
    aspect_breakdown: dict[str, Counter] = {}
    emotion_counts: Counter = Counter()
    complaint_counts: Counter = Counter()
    urgency_counts: Counter = Counter()
    for row in records:
        for aspect in row.get("aspects", []):
            name, label = aspect.get("aspect", "unknown"), aspect.get("sentiment", "unavailable")
            if label in {"positive", "neutral", "negative"}:
                aspect_breakdown.setdefault(name, Counter())[label] += 1
        emotions = row.get("emotions", {})
        if isinstance(emotions, dict):
            for emotion in emotions.get("predictions", []):
                emotion_counts[emotion.get("label", "unknown")] += 1
        complaint = row.get("complaint_analysis", {})
        if isinstance(complaint, dict):
            if complaint.get("urgency"):
                urgency_counts[complaint["urgency"]] += 1
            for item in complaint.get("categories", []):
                complaint_counts[item.get("category", "unknown")] += 1
    return {
        "total": len(records),
        "sentiments": dict(sentiment_counts),
        "languages": dict(language_counts),
        "negative_count": len(negative_rows),
        "negative_aspects": negative_aspects.most_common(5),
        "negative_terms": negative_terms.most_common(8),
        "positive_aspects": positive_aspects.most_common(5),
        "aspect_sentiment": [
            {"aspect": name, "positive": counts["positive"], "neutral": counts["neutral"],
             "negative": counts["negative"], "total": sum(counts.values())}
            for name, counts in sorted(aspect_breakdown.items(), key=lambda item: sum(item[1].values()), reverse=True)[:8]
        ],
        "emotions": dict(emotion_counts),
        "complaints": dict(complaint_counts),
        "urgency": dict(urgency_counts),
        "high_urgency_count": urgency_counts.get("high", 0),
        "negative_examples": [row for row in negative_rows[:5]],
        "evidence_note": "All counts come from stored feedback analyses. Aspect and keyword groups use the documented lexical baseline.",
    }
