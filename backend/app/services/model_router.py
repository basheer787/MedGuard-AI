from dataclasses import dataclass, field

import httpx

from app.core.config import settings
from app.models.document import AIExecution

TEXT_TASKS = {"clinical_extraction", "discharge_summary", "verification", "document_qa", "evaluation"}


def recent_provider_performance(db, task: str) -> dict[tuple[str, str], dict]:
    """Observed successful/failed execution rates and latency; not a clinical quality benchmark."""
    rows = (db.query(AIExecution.provider, AIExecution.model, AIExecution.outcome, AIExecution.latency_ms)
            .filter(AIExecution.task == task)
            .order_by(AIExecution.id.desc()).limit(100).all())
    values: dict[tuple[str, str], list] = {}
    for provider, model, outcome, latency in rows:
        group = values.setdefault((provider, model), [0, 0, 0])
        group[0] += 1
        group[1] += int(outcome == "success")
        if outcome == "success" and latency:
            group[2] += latency
    result = {key: {"samples": count, "success_rate": successes / count,
                    "avg_latency_ms": latency_sum / max(1, successes)}
              for key, (count, successes, latency_sum) in values.items()}
    for provider in {key[0] for key in values}:
        rows_for_provider = [aggregate for key, aggregate in values.items() if key[0] == provider]
        count = sum(row[0] for row in rows_for_provider)
        successes = sum(row[1] for row in rows_for_provider)
        latency_sum = sum(row[2] for row in rows_for_provider)
        result[(provider, "*")] = {"samples": count, "success_rate": successes / count,
                                   "avg_latency_ms": latency_sum / max(1, successes)}
    return result


@dataclass
class RoutingDecision:
    provider: str
    model: str
    reason: str
    estimated_cost: str = "Free-policy route; provider quota may apply"
    fallbacks: list[dict] = field(default_factory=list)


def _health_and_models(provider: str, url: str, headers: dict[str, str] | None = None,
                       configured_model: str = "") -> tuple[bool, list[str]]:
    try:
        response = httpx.get(url, headers=headers, timeout=2.0)
        if not response.is_success:
            return False, []
        payload = response.json()
        rows = payload.get("models", []) if provider == "gemini" else payload.get("data", [])
        model_ids = set()
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            name = row.get("name") or row.get("id")
            if not isinstance(name, str):
                continue
            if provider == "gemini":
                if "generateContent" not in row.get("supportedGenerationMethods", []):
                    continue
                name = name.removeprefix("models/")
            model_ids.add(name)
        matches = configured_model in model_ids or f"models/{configured_model}" in model_ids
        # OpenRouter's dynamic free router is an alias rather than a concrete model catalog entry.
        if provider == "openrouter" and configured_model == "openrouter/free":
            matches = True
        return True, [configured_model] if configured_model and matches else []
    except httpx.HTTPError:
        return False, []
    except (ValueError, TypeError):
        return False, []


def available_provider_catalog() -> list[dict]:
    ollama_response = None
    ollama_models: list[str] = []
    try:
        ollama_response = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=1.5)
        ollama_response.raise_for_status()
        ollama_models = [item.get("name", "") for item in ollama_response.json().get("models", []) if item.get("name")]
    except (httpx.HTTPError, ValueError):
        pass

    items = [{
        "provider": "ollama", "label": "Ollama (local)", "configured": bool(ollama_models),
        "healthy": bool(ollama_response and ollama_response.is_success),
        "free_policy_eligible": True, "models": ollama_models,
        "capabilities": ["text", "structured_output"], "tasks": sorted(TEXT_TASKS),
        "context_chars": 30000, "benchmark": {"samples": 0, "success_rate": None, "avg_latency_ms": None},
        "note": "Install/start Ollama and pull a model. Prompts stay on this computer.",
    }]

    definitions = [
        ("gemini", "Google Gemini API", settings.gemini_api_key, settings.gemini_model,
         settings.gemini_free_tier_enabled, "https://generativelanguage.googleapis.com/v1beta/models",
         {"x-goog-api-key": settings.gemini_api_key} if settings.gemini_api_key else {},
         "Requires a key and explicit confirmation of current free-tier eligibility/data terms."),
        ("openrouter", "OpenRouter API", settings.openrouter_api_key, settings.openrouter_model,
         settings.openrouter_free_tier_enabled, "https://openrouter.ai/api/v1/models",
         {"Authorization": f"Bearer {settings.openrouter_api_key}"} if settings.openrouter_api_key else {},
         "Verify the selected model's price, limits, and data terms before enabling."),
        ("openai", "OpenAI API", settings.openai_api_key, settings.openai_model,
         False, "https://api.openai.com/v1/models",
         {"Authorization": f"Bearer {settings.openai_api_key}"} if settings.openai_api_key else {},
         "Paid calls stay disabled unless separately enabled; never eligible under free-only policy."),
    ]
    for provider, label, key, model, free_enabled, url, headers, note in definitions:
        configured = bool(key and model and (provider != "openai" or settings.openai_paid_calls_enabled))
        healthy, available_models = _health_and_models(provider, url, headers, model) if configured else (False, [])
        items.append({
            "provider": provider, "label": label, "configured": configured,
            "healthy": bool(configured and healthy),
            "free_policy_eligible": bool(free_enabled and provider != "openai"),
            "models": available_models, "capabilities": ["text", "structured_output"],
            "tasks": sorted(TEXT_TASKS), "context_chars": 60000,
            "benchmark": {"samples": 0, "success_rate": None, "avg_latency_ms": None}, "note": note,
        })
    return items


def choose_model(mode: str, task: str, selected_provider: str | None = None,
                 selected_model: str | None = None, *, input_chars: int = 0,
                 provider_performance: dict[tuple[str, str], dict] | None = None,
                 provider_catalog: list[dict] | None = None,
                 excluded_models: set[tuple[str, str]] | None = None) -> RoutingDecision:
    if mode not in {"manual", "automatic"}:
        raise ValueError("mode must be 'manual' or 'automatic'")
    if task == "image_analysis":
        raise ValueError("Text-only providers cannot process image_analysis; use the research vision endpoint.")
    if task not in TEXT_TASKS:
        raise ValueError(f"Unsupported task '{task}'.")
    catalog = provider_catalog if provider_catalog is not None else available_provider_catalog()
    excluded_models = excluded_models or set()
    eligible = [item for item in catalog
                if item["configured"] and item["healthy"] and item["free_policy_eligible"]
                and item["models"]
                and task in item["tasks"] and "structured_output" in item["capabilities"]
                and input_chars <= item["context_chars"]
                and (item["provider"], item["models"][0]) not in excluded_models
                and (item["provider"], "*") not in excluded_models]

    if mode == "manual":
        if not selected_provider:
            raise ValueError("Manual mode requires selected_provider")
        provider = next((item for item in catalog if item["provider"] == selected_provider), None)
        if not provider or not provider["configured"]:
            raise ValueError(f"Provider '{selected_provider}' is not available or configured")
        if settings.ai_cost_policy == "free_only" and not provider["free_policy_eligible"]:
            raise ValueError("Provider is blocked by the free-only cost policy")
        if not provider["healthy"]:
            raise ValueError(f"Provider '{selected_provider}' is currently unhealthy or unreachable")
        if task not in provider["tasks"] or "structured_output" not in provider["capabilities"]:
            raise ValueError(f"Provider '{selected_provider}' does not support task '{task}' with structured output")
        if input_chars > provider["context_chars"]:
            raise ValueError(f"Input exceeds provider '{selected_provider}' context limit")
        model = selected_model or (provider["models"][0] if provider["models"] else None)
        if not model or model not in provider["models"]:
            raise ValueError("Selected model is not in the configured provider model list")
        if (selected_provider, model) in excluded_models or (selected_provider, "*") in excluded_models:
            raise ValueError("Selected provider/model is excluded from this independent verification run")
        estimate = "0 (local)" if selected_provider == "ollama" else "Free-tier quota; actual cost depends on provider terms"
        return RoutingDecision(selected_provider, model,
                               "Manual choice validated for health, task, context, structured output, and cost policy.", estimate)

    if not eligible:
        raise ValueError("No healthy, configured, free-policy-eligible provider supports this task and input size.")

    performance = provider_performance or {}
    def score(item: dict) -> tuple[float, float, float, str]:
        model_name = item["models"][0]
        observed = performance.get((item["provider"], model_name), performance.get((item["provider"], "*"), {}))
        success = observed.get("success_rate")
        latency = observed.get("avg_latency_ms")
        # Lack of history is neutral and disclosed; it does not masquerade as a benchmark.
        return (float(success) if success is not None else 0.5,
                1.0 / (1.0 + float(latency)) if latency is not None else 0.0,
                min(item["context_chars"], 60000) / 60000,
                item["provider"])

    ranked = sorted(eligible, key=score, reverse=True)
    winner = ranked[0]
    metric = performance.get((winner["provider"], winner["models"][0]),
                             performance.get((winner["provider"], "*"), {}))
    reason = (f"Automatic backend selection: free policy, healthy provider, task/structured-output support, "
              f"and input context fit; observed history {metric.get('samples', 0)} sample(s).")
    fallbacks = [{"provider": item["provider"], "model": item["models"][0],
                  "reason": "Next ranked healthy, task-compatible free-policy route."} for item in ranked[1:]]
    return RoutingDecision(winner["provider"], winner["models"][0], reason, fallbacks=fallbacks)
