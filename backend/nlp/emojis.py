"""Emoji extraction and cautious context-aware signal interpretation."""

from __future__ import annotations

import re

POSITIVE_CUES = ("happy", "love", "excellent", "great", "amazing", "good", "excited",
                 "wonderful", "perfect", "thank", "grateful", "awesome")
NEGATIVE_CUES = ("lost", "late", "bad", "poor", "broken", "refund", "issue", "problem",
                 "hate", "terrible", "disappointed", "angry", "slow", "charged twice")
EMOJI_SIGNALS = {
    "😍": ("admiration", "positive"), "❤️": ("affection", "positive"),
    "❤": ("affection", "positive"), "😡": ("anger", "negative"),
    "😠": ("anger", "negative"), "😭": ("sadness or overwhelming emotion", "ambiguous"),
    "😂": ("amusement; may also accompany sarcasm or frustration", "ambiguous"),
    "😢": ("sadness", "negative"), "😞": ("disappointment", "negative"),
    "😊": ("warmth or happiness", "positive"), "😁": ("happiness", "positive"),
    "👍": ("approval", "positive"), "👎": ("disapproval", "negative"),
}
FALLBACK_DESCRIPTIONS = {
    "😍": "smiling face with heart-eyes", "❤️": "red heart", "❤": "red heart",
    "😭": "loudly crying face", "😡": "enraged face", "😠": "angry face",
    "😂": "face with tears of joy", "😢": "crying face", "😞": "disappointed face",
    "😊": "smiling face with smiling eyes", "😁": "beaming face with smiling eyes",
    "👍": "thumbs up", "👎": "thumbs down",
}
FALLBACK_EMOJI_PATTERN = re.compile("|".join(
    re.escape(value) for value in sorted(FALLBACK_DESCRIPTIONS, key=len, reverse=True)
))


def _text_context(text: str, sentiment: str | None) -> str:
    folded = text.casefold()

    def has_unnegated_cue(cues: tuple[str, ...]) -> bool:
        for cue in cues:
            for match in re.finditer(r"\b" + re.escape(cue) + r"\b", folded):
                prefix = folded[max(0, match.start() - 32):match.start()]
                preceding = re.findall(r"[a-z']+", prefix)[-3:]
                if "not" in preceding and preceding[-2:] != ["not", "only"]:
                    continue
                if "never" in preceding or "hardly" in preceding:
                    continue
                return True
        return False

    if has_unnegated_cue(POSITIVE_CUES):
        return "positive_text_cues"
    if has_unnegated_cue(NEGATIVE_CUES):
        return "negative_text_cues"
    if sentiment in {"positive", "negative"}:
        return f"model_{sentiment}"
    return "unclear_text_context"


def analyze_emojis(text: str, *, text_sentiment: str | None = None) -> dict:
    """Extract supported Unicode emoji and keep text polarity as a separate signal."""
    context = _text_context(text, text_sentiment)
    try:
        import emoji
        matches = emoji.emoji_list(text)
        describe = lambda value: emoji.demojize(value).strip(":").replace("_", " ")
        status = "analyzed"
    except ImportError:
        matches = [{"emoji": match.group(0), "match_start": match.start(), "match_end": match.end()}
                   for match in FALLBACK_EMOJI_PATTERN.finditer(text)]
        describe = lambda value: FALLBACK_DESCRIPTIONS[value]
        status = "analyzed_fallback"
    output = []
    conflicting_signal = False
    for match in matches:
        value = match["emoji"]
        description = describe(value)
        signal, polarity = EMOJI_SIGNALS.get(value, ("context-dependent signal", "ambiguous"))
        interpretation = signal
        if value == "😭":
            if context in {"positive_text_cues", "model_positive"}:
                interpretation = "may express overwhelming happiness in this positive context"
                polarity = "positive_context"
            elif context in {"negative_text_cues", "model_negative"}:
                interpretation = "may reinforce sadness or distress in this negative context"
                polarity = "negative_context"
            else:
                interpretation = "ambiguous here; can express sadness or overwhelming happiness"
        elif value == "😂" and context == "negative_text_cues":
            interpretation = "amusement emoji beside negative text; sarcasm or frustration is possible, not predicted"
        elif value in {"😡", "😠"} and context == "positive_text_cues":
            interpretation = "angry emoji conflicts with positive wording; possible text-emoji mismatch"

        if text_sentiment == "positive" and polarity == "negative":
            conflicting_signal = True
        if text_sentiment == "negative" and polarity == "positive":
            conflicting_signal = True
        output.append({"emoji": value, "description": description,
                       "position": match["match_start"], "end": match["match_end"],
                       "signal": signal, "context": context,
                       "interpretation": interpretation})

    return {"status": status, "emojis": output,
            "text_sentiment": text_sentiment,
            "text_emoji_disagreement": conflicting_signal,
            "final_sentiment_source": "text_sentiment_model",
            "note": ("Emoji signals use the emoji package." if status == "analyzed"
                     else "Common emoji are extracted by a built-in fallback; install the emoji package for full Unicode coverage.")
            + " Interpretation is heuristic and never overrides the text sentiment model."}
