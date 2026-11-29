from __future__ import annotations

import time
from time import sleep
from dataclasses import dataclass

import httpx

from app.core.config import settings
from app.services.model_router import choose_model, recent_provider_performance


@dataclass
class ModelResult:
    provider: str
    model: str
    text: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    fallback_used: bool = False
    routing_reason: str = ""


class ModelUnavailable(RuntimeError):
    pass


def _call(provider: str, model: str, prompt: str, system: str) -> tuple[str, int | None, int | None, str]:
    timeout = settings.ai_request_timeout_seconds
    if provider == "ollama":
        response = httpx.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={"model": model, "stream": False, "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": prompt}],
                 "options": {"temperature": 0.1}}, timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["message"]["content"], payload.get("prompt_eval_count"), payload.get("eval_count"), payload.get("model", model)
    if provider == "gemini":
        if not settings.gemini_api_key or not settings.gemini_model:
            raise ModelUnavailable("Gemini is not configured.")
        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": settings.gemini_api_key},
            json={"systemInstruction": {"parts": [{"text": system}]},
                  "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                  "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"}},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        text = "".join(part.get("text", "") for part in payload["candidates"][0]["content"]["parts"])
        usage = payload.get("usageMetadata", {})
        return text, usage.get("promptTokenCount"), usage.get("candidatesTokenCount"), model
    compatible = {
        "openai": ("https://api.openai.com/v1/chat/completions", settings.openai_api_key),
        "openrouter": ("https://openrouter.ai/api/v1/chat/completions", settings.openrouter_api_key),
    }
    if provider in compatible:
        endpoint, api_key = compatible[provider]
        if provider == "openai" and not settings.openai_paid_calls_enabled:
            raise ModelUnavailable("OpenAI calls are disabled. Explicitly enable paid calls to authorize them.")
        if not api_key:
            raise ModelUnavailable(f"{provider} is not configured.")
        headers = {"Authorization": f"Bearer {api_key}"}
        if provider == "openrouter":
            headers["HTTP-Referer"] = "https://medguard-ai.local"
            headers["X-OpenRouter-Title"] = "MedGuard AI academic prototype"
        response = httpx.post(
            endpoint,
            headers=headers,
            json={"model": model, "messages": [{"role": "system", "content": system},
                                                    {"role": "user", "content": prompt}],
                  "temperature": 0.1, "response_format": {"type": "json_object"}},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        usage = payload.get("usage", {})
        return payload["choices"][0]["message"]["content"], usage.get("prompt_tokens"), usage.get("completion_tokens"), payload.get("model", model)
    raise ModelUnavailable(f"Provider '{provider}' is not supported.")


def execute_text(*, task: str, prompt: str, system: str, routing_mode: str = "automatic",
                 provider: str | None = None, model: str | None = None, db=None,
                 excluded_models: set[tuple[str, str]] | None = None) -> ModelResult:
    if len(prompt) > 60_000:
        raise ModelUnavailable("Input exceeds the safe 60,000-character model gateway limit; narrow it to selected evidence.")
    performance = recent_provider_performance(db, task) if db is not None else None
    decision = choose_model(routing_mode, task, provider, model, input_chars=len(prompt),
                            provider_performance=performance, excluded_models=excluded_models)
    candidates = [(decision.provider, decision.model, decision.reason)]
    if routing_mode == "automatic":
        for item in decision.fallbacks:
            candidates.append((item["provider"], item["model"], item["reason"]))
    errors = []
    for index, (candidate_provider, candidate_model, reason) in enumerate(candidates[:5]):
        for attempt in range(2):
            started = time.perf_counter()
            try:
                text, input_tokens, output_tokens, actual_model = _call(candidate_provider, candidate_model, prompt, system)
                return ModelResult(candidate_provider, actual_model, text,
                                   int((time.perf_counter() - started) * 1000), input_tokens,
                                   output_tokens, index > 0, reason)
            except (httpx.HTTPError, ValueError, KeyError, IndexError, ModelUnavailable) as exc:
                errors.append(f"{candidate_provider}: attempt {attempt + 1} {type(exc).__name__}")
                if attempt == 0:
                    sleep(0.25)
    raise ModelUnavailable("No eligible model completed the request. " + "; ".join(errors))
