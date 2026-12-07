import pytest

from app.core.config import settings
from app.services import model_router
from app.services.model_router import choose_model


def provider(name, model, *, free=True, healthy=True, tasks=None, capabilities=None, context=60000):
    return {
        "provider": name, "configured": True, "healthy": healthy,
        "free_policy_eligible": free, "models": [model],
        "tasks": tasks or sorted(model_router.TEXT_TASKS),
        "capabilities": capabilities or ["text", "structured_output"],
        "context_chars": context,
    }


def test_automatic_router_rejects_when_no_provider(monkeypatch):
    monkeypatch.setattr(model_router, "available_provider_catalog", lambda: [])
    with pytest.raises(ValueError, match="No healthy, configured"):
        choose_model("automatic", "clinical_extraction")


def test_manual_requires_provider(monkeypatch):
    monkeypatch.setattr(model_router, "available_provider_catalog", lambda: [])
    with pytest.raises(ValueError, match="requires selected_provider"):
        choose_model("manual", "clinical_extraction")


def test_manual_selects_only_requested_model_after_backend_validation(monkeypatch):
    catalog = [provider("first", "model-a"), provider("chosen", "model-b")]
    monkeypatch.setattr(model_router, "available_provider_catalog", lambda: catalog)
    selected = choose_model("manual", "discharge_summary", "chosen", "model-b")
    assert (selected.provider, selected.model) == ("chosen", "model-b")
    assert "validated" in selected.reason


@pytest.mark.parametrize("catalog, selected_provider, input_chars, message", [
    ([provider("paid", "model", free=False)], "paid", 5, "free-only"),
    ([provider("down", "model", healthy=False)], "down", 5, "unhealthy"),
    ([provider("small", "model", context=4)], "small", 5, "context limit"),
    ([provider("nojson", "model", capabilities=["text"])], "nojson", 5, "structured output"),
    ([provider("wrongtask", "model", tasks=["document_qa"])], "wrongtask", 5, "does not support task"),
])
def test_manual_rejects_invalid_routes(monkeypatch, catalog, selected_provider, input_chars, message):
    monkeypatch.setattr(model_router, "available_provider_catalog", lambda: catalog)
    with pytest.raises(ValueError, match=message):
        choose_model("manual", "clinical_extraction", selected_provider, "model", input_chars=input_chars)


def test_automatic_uses_health_cost_capability_context_and_observed_performance(monkeypatch):
    catalog = [
        provider("fast-but-unhealthy", "bad", healthy=False),
        provider("paid", "paid", free=False),
        provider("wrong-task", "unsupported", tasks=["document_qa"]),
        provider("short-context", "short", context=10),
        provider("baseline", "small"),
        provider("best", "accurate"),
    ]
    monkeypatch.setattr(model_router, "available_provider_catalog", lambda: catalog)
    decision = choose_model("automatic", "clinical_extraction", input_chars=100,
                            provider_performance={
                                ("baseline", "small"): {"samples": 4, "success_rate": .5, "avg_latency_ms": 900},
                                ("best", "accurate"): {"samples": 4, "success_rate": 1.0, "avg_latency_ms": 500},
                            })
    assert (decision.provider, decision.model) == ("best", "accurate")
    assert [item["provider"] for item in decision.fallbacks] == ["baseline"]


def test_remote_health_requires_configured_model_to_be_listed(monkeypatch):
    class Response:
        is_success = True

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"id": "model-a"}, {"id": "model-b"}]}

    monkeypatch.setattr(model_router.httpx, "get", lambda *args, **kwargs: Response())
    assert model_router._health_and_models("remote", "https://provider.test/models", {}, "model-b") == (True, ["model-b"])
    assert model_router._health_and_models("remote", "https://provider.test/models", {}, "missing") == (True, [])


def test_independent_automatic_route_excludes_generator(monkeypatch):
    catalog = [provider("generator", "draft-model"), provider("second", "review-model")]
    monkeypatch.setattr(model_router, "available_provider_catalog", lambda: catalog)
    decision = choose_model("automatic", "verification", excluded_models={("generator", "draft-model")})
    assert (decision.provider, decision.model) == ("second", "review-model")
    assert all((row["provider"], row["model"]) != ("generator", "draft-model") for row in decision.fallbacks)
