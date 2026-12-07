"""Conservative English slang and spelling normalization."""

from __future__ import annotations

import importlib.resources
import json
import os
import re
from functools import lru_cache
from pathlib import Path

DEFAULT_SLANG = {
    "wht": "what", "gud": "good", "delivary": "delivery", "recived": "received",
    "vry": "very", "luv": "love", "plz": "please", "awsm": "awesome",
    "hw": "how", "u": "you", "thnks": "thanks",
}
WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")


def _load_slang_dictionary() -> dict[str, str]:
    result = dict(DEFAULT_SLANG)
    dictionary_path = os.getenv("NLP_SLANG_DICTIONARY", "data/slang_dictionary.json").strip()
    if not dictionary_path:
        return result
    path = Path(dictionary_path)
    if not path.is_file():
        return result
    try:
        custom = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return result
    if isinstance(custom, dict):
        for source, target in custom.items():
            if (isinstance(source, str) and isinstance(target, str)
                    and source.strip() and target.strip()):
                result[source.strip().casefold()] = target.strip()
    return result


@lru_cache(maxsize=1)
def _symspell():
    from symspellpy import SymSpell

    spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
    dictionary = importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
    if not spell.load_dictionary(str(dictionary), term_index=0, count_index=1):
        raise RuntimeError("SymSpell's bundled English frequency dictionary could not be loaded.")
    # Keep explicit brand/customer vocabulary from being outvoted by corpus frequency.
    for word in ("multilingua", "symspell", "minilm", "codex", "render", "neon"):
        spell.create_dictionary_entry(word, 10_000_000)
    return spell


def _match_case(source: str, target: str) -> str:
    if source.isupper():
        return target.upper()
    if source[:1].isupper():
        return target[:1].upper() + target[1:]
    return target


def correct_text(text: str, *, language_code: str, protected_terms: tuple[str, ...] = (),
                 enabled: bool = True) -> dict:
    """Apply explicit slang first, then cautious SymSpell edits for English only."""
    if not enabled:
        return {"text": text, "status": "disabled", "changes": [], "method": "disabled"}
    if language_code != "en":
        return {"text": text, "status": "unsupported_language", "changes": [],
                "method": "english_only"}

    slang = _load_slang_dictionary()
    protected = {term.casefold() for term in protected_terms if term}
    changes: list[dict[str, object]] = []
    spell = None
    spell_error = False

    def replace(match: re.Match[str]) -> str:
        nonlocal spell, spell_error
        token = match.group(0)
        folded = token.casefold()
        if folded in protected:
            return token
        target = slang.get(folded)
        source = "custom_slang"
        if target is None and (token.isupper() or token[:1].isupper()):
            return token
        if target is None and len(token) >= 4:
            if spell is None and not spell_error:
                try:
                    spell = _symspell()
                except (ImportError, OSError, RuntimeError):
                    spell_error = True
            if spell is not None:
                from symspellpy import Verbosity

                distance = 1 if len(token) < 8 else 2
                suggestions = spell.lookup(token.lower(), Verbosity.CLOSEST,
                                           max_edit_distance=distance, include_unknown=True)
                if suggestions and suggestions[0].term.casefold() != folded:
                    # Ignore less-frequent candidate changes if they are not a close edit.
                    target = suggestions[0].term
                    source = "symspell"
        if target is None or target.casefold() == folded:
            return token
        corrected = _match_case(token, target)
        changes.append({"original": token, "corrected": corrected, "method": source,
                        "start": match.start(), "end": match.end()})
        return corrected

    corrected_text = WORD_RE.sub(replace, text)
    status = "corrected" if changes else "no_changes"
    if spell_error:
        status = "slang_only" if changes else "symspell_unavailable"
    return {"text": corrected_text, "status": status, "changes": changes,
            "method": "custom_slang_and_symspell" if not spell_error
            else "custom_slang_only"}
