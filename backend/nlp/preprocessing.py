"""Conservative text cleaning that preserves sentiment-bearing content."""

from __future__ import annotations

import re
import unicodedata

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace without removing punctuation or negation."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    value = unicodedata.normalize("NFKC", text).strip()
    value = URL_RE.sub(" <URL> ", value)
    return SPACE_RE.sub(" ", value).strip()


def validate_text(text: str, *, max_chars: int = 10_000) -> str:
    value = normalize_text(text)
    if not value:
        raise ValueError("feedback text is empty")
    if len(value) > max_chars:
        raise ValueError(f"feedback text exceeds {max_chars} characters")
    return value
