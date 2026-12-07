"""Lazy multilingual OPUS-MT adapter; translation is optional and local."""

from __future__ import annotations

from functools import lru_cache


MODEL_ID = "Helsinki-NLP/opus-mt-mul-en"
# Aliases from the language detector for source languages represented in the
# upstream multilingual model. Unsupported codes are returned explicitly.
SUPPORTED_LANGUAGES = {
    "af", "ar", "as", "bg", "be", "bn", "bo", "br", "ca", "cs", "cy", "da",
    "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "gu", "he", "hi",
    "hr", "hu", "id", "is", "it", "ja", "jv", "ka", "kn", "km", "lo", "lt",
    "lv", "mk", "ml", "mr", "my", "ne", "nl", "no", "or", "pa", "pl", "pt",
    "ro", "ru", "si", "sk", "sl", "sq", "sr", "sv", "sw", "ta", "te", "th",
    "tr", "uk", "ur", "vi", "zh",
}


@lru_cache(maxsize=1)
def _load_components(model_id: str):
    """Load the pinned local cache first; contact the Hub only on first use."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    try:
        model_dir = snapshot_download(repo_id=model_id, local_files_only=True)
    except LocalEntryNotFoundError:
        model_dir = snapshot_download(repo_id=model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    model.eval()
    return tokenizer, model


def translate_to_english(text: str, source_language: str, *, enabled: bool = False) -> dict:
    if source_language == "en":
        return {"text": text, "translated": False, "status": "already_english", "model": None}
    if not enabled:
        return {"text": None, "translated": False, "status": "disabled_by_default", "model": None}
    if source_language not in SUPPORTED_LANGUAGES:
        return {"text": None, "translated": False, "status": "unsupported_language", "model": None}
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: F401
    except ImportError:
        return {"text": None, "translated": False, "status": "dependencies_missing", "model": None}
    try:
        tokenizer, model = _load_components(MODEL_ID)
    except (OSError, RuntimeError, ValueError) as exc:
        return {"text": None, "translated": False, "status": "model_unavailable", "model": MODEL_ID,
                "note": str(exc)}
    try:
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            generated = model.generate(**encoded, max_new_tokens=512)
    except (OSError, RuntimeError, ValueError) as exc:
        return {"text": None, "translated": False, "status": "model_unavailable", "model": MODEL_ID,
                "note": str(exc)}
    return {"text": tokenizer.batch_decode(generated, skip_special_tokens=True)[0],
            "translated": True, "status": "ok", "model": MODEL_ID, "runtime": "cpu"}
