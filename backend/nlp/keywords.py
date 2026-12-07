"""Lightweight, explainable keyword and aspect baseline."""

from __future__ import annotations

import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]{2,}|[\u0900-\u0D7F]{2,}")
STOPWORDS = set("the and was were this that with have has had for from but not very is are it a an to of in on i we they my our your product service customer good bad all".split())

# Explicit baseline vocabulary. Results are labeled as heuristic in the API/UI.
ASPECT_TERMS = {
    "delivery": ("delivery", "shipping", "late", "courier", "dispatch"),
    "product_quality": ("quality", "broken", "defective", "durable", "camera", "battery"),
    "customer_support": ("support", "service", "agent", "staff", "representative"),
    "pricing": ("price", "pricing", "cost", "expensive", "cheap", "value"),
    "payment": ("payment", "paid", "billing", "charged", "transaction"),
    "refund": ("refund", "return", "reimburse", "replacement"),
    "packaging": ("packaging", "package", "packaged", "box"),
}
POSITIVE = {"excellent", "great", "good", "love", "fast", "helpful", "easy", "perfect", "reliable", "thanks"}
NEGATIVE = {"bad", "poor", "late", "broken", "defective", "slow", "hate", "terrible", "wrong", "damaged"}
NEGATORS = {"not", "no", "never", "hardly"}


def extract_keywords(text: str, limit: int = 8) -> list[dict[str, object]]:
    words = [w.lower() for w in TOKEN_RE.findall(text)]
    counts = Counter(w for w in words if w not in STOPWORDS)
    total = max(1, len(words))
    return [{"term": term, "score": round(count / total, 3)} for term, count in counts.most_common(limit)]


def extract_aspects(text: str) -> list[dict[str, object]]:
    """Return aspect-level heuristic labels; not a validated ABSA model."""
    clauses = re.split(r"\b(?:but|however|although|yet)\b|(?<=[.!?;])\s*", text.lower())
    aspect_polarities: dict[str, list[tuple[str, list[str]]]] = {}
    for aspect, terms in ASPECT_TERMS.items():
        for clause in clauses:
            tokens = re.findall(r"[a-z]+", clause)
            matched = sorted(set(tokens).intersection(terms))
            if not matched:
                continue
            pos = neg = 0
            for index, token in enumerate(tokens):
                is_positive = token in POSITIVE
                is_negative = token in NEGATIVE
                if is_positive or is_negative:
                    negated = any(word in NEGATORS for word in tokens[max(0, index - 3):index])
                    if negated:
                        is_positive, is_negative = is_negative, is_positive
                    pos += int(is_positive)
                    neg += int(is_negative)
            polarity = "positive" if pos and not neg else "negative" if neg and not pos else "mixed" if pos and neg else "neutral"
            aspect_polarities.setdefault(aspect, []).append((polarity, matched))

    output = []
    for aspect, observations in aspect_polarities.items():
        labels = {label for label, _ in observations}
        polarity = labels.pop() if len(labels) == 1 else "mixed"
        matched = sorted({term for _, terms in observations for term in terms})
        output.append({"aspect": aspect, "sentiment": polarity, "matched_terms": matched,
                       "method": "clause_lexicon_baseline"})
    return output
