# NLP Workflow (Current Implementation)

This describes the implemented Phase 1–2 preprocessing path. It does not claim that the heuristic emoji interpretation is a trained context model.

## Text representations

1. `original_text` preserves the exact string submitted for new analyses.
2. `normalized_text` applies the existing Unicode NFKC, URL marker, and whitespace cleanup.
3. `corrected_text` is populated only when the English correction module changes words.
4. The analysis uses corrected text when available; otherwise it uses normalized text. Translation, when enabled, receives that analysis text.
5. Existing `feedback_text` remains normalized for API compatibility. `raw_text_status` distinguishes exact new input from migrated historical values.

Negation, punctuation, and emoji remain present through normalization and correction.

## English spelling and slang

- The default editable map is `data/slang_dictionary.json`; `NLP_SLANG_DICTIONARY` can point to a replacement JSON object of `source: target` mappings.
- Explicit slang mappings run before spell correction and each edit records original word, replacement, method, and character offsets.
- SymSpell uses its packaged English frequency dictionary when installed. The implementation restricts edit distance and skips title-case/uppercase tokens and product terms provided with the request.
- Correction is English-only and can be disabled per single or batch analysis request. Other detected languages remain unchanged.
- SymSpell 6.10.2 is installed in the current project environment and its typo-correction path is verified. If it cannot import in another environment, explicit slang mappings still work and the response identifies the reduced mode. `requirements-api.txt` and `requirements.txt` declare the dependency.
- This is a conservative baseline, not a learned correction model. Review changed terms before using them in a sensitive workflow.

## Emoji extraction and context signals

- The installed `emoji` 2.16.0 package extracts supported Unicode emoji and their positions; the package-backed path is verified.
- A built-in fallback recognizes the common emojis used in the project examples when the dependency is unavailable. Full Unicode coverage requires installing the declared package.
- The analyzer reports emoji descriptions and separate possible signals. It checks a small English cue list and the sentiment model output to distinguish positive wording with 😭 from negative wording with 😭.
- 😭 remains ambiguous without sufficient context. 😂 can be compatible with amusement, sarcasm, or frustration; sarcasm is not asserted. Positive wording paired with 😡 is reported as a mismatch.
- Emoji output is heuristic and never overrides the text sentiment classifier. No confidence score is claimed for emoji interpretation.
- The stored `emoji_signals` payload and `corrections` list support later review and dashboard work.

## Dependency references

- SymSpellPy's installation guide documents its bundled frequency dictionary and loading path: [symspellpy installation](https://symspellpy.readthedocs.io/en/latest/users/installing.html).
- Emoji's API documents `emoji_list()` positions and `demojize()` descriptions: [emoji API reference](https://emoji-python.readthedocs.io/en/stable/api.html).
- Package metadata lists SymSpellPy as MIT licensed and emoji as BSD licensed: [symspellpy on PyPI](https://pypi.org/project/symspellpy/), [emoji on PyPI](https://pypi.org/project/emoji/).
