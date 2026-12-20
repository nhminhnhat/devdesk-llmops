"""Offline async API tests for `backend/api/llm.py`, `chat.py`, and `main.py`."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.api.chat import GatewayService
from backend.api.llm import build_structured_output_kwargs, extract_message_text
from backend.core.cache import InMemoryCacheBackend
from backend.core.config import load_settings
from backend.core.routing import load_routing_config
from backend.main import create_app
from backend.models.chat import ChatMessage, RouteDecision, RouteName


class CountingClassifier:
    """Records how many times auto-routing was invoked."""

    def __init__(self, route: RouteName = "sql_copilot") -> None:
        self._route: RouteName = route
        self.calls = 0

    async def classify(self, messages: list[ChatMessage]) -> RouteName:
        self.calls += 1
        return self._route


class MockLLMInvoker:
    """Deterministic async mock replacing Modal vLLM / Ollama in CI tests."""

    def __init__(self, raw_response: str) -> None:
        self.raw_response = raw_response
        self.calls = 0

    async def generate(
        self,
        *,
        route: RouteName,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> tuple[str, str, str]:
        self.calls += 1
        return "mock_provider", f"{route}-mock-lora", self.raw_response


def _build_test_app(
    raw_response: str,
    *,
    route: RouteName = "sql_copilot",
    namespace: str = "devdesk:test:v1",
):
    settings = load_settings(load_env_file=False).model_copy(
        update={
            "cache_backend": "memory",
            "cache_namespace": namespace,
            "sql_default_row_limit": 1000,
        }
    )
    routing_config, rendered_prompts = load_routing_config()
    classifier = CountingClassifier(route=route)
    llm = MockLLMInvoker(raw_response)
    cache = InMemoryCacheBackend()
    gateway = GatewayService(
        settings=settings,
        routing_config=routing_config,
        rendered_prompts=rendered_prompts,
        cache=cache,
        classifier=classifier,
        llm=llm,
    )
    return create_app(gateway=gateway), classifier, llm


def test_health_routes_and_metrics_endpoints() -> None:
    """Ops endpoints return healthy metadata and expose Prometheus metrics text."""
    app, _, _ = _build_test_app(
        json.dumps({"sql": "SELECT 1", "tables_used": [], "is_read_only": True})
    )
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        routes = client.get("/v1/routes")
        assert routes.status_code == 200
        assert set(routes.json()["routes"]) == {"sql_copilot", "python_code"}

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "devdesk_gateway_requests_total" in metrics.text


@pytest.mark.asyncio
async def test_post_chat_sql_cache_miss_then_hit_and_limit_rewrite() -> None:
    """First call misses cache and appends LIMIT 1000; second identical call hits cache ($0 LLM)."""
    raw_sql = json.dumps(
        {"sql": "SELECT * FROM orders", "tables_used": ["orders"], "is_read_only": True}
    )
    app, classifier, llm = _build_test_app(raw_sql, route="sql_copilot")
    body = {"messages": [{"role": "user", "content": "Show all orders"}], "route": "auto"}

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.post("/v1/chat", json=body)
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["cache_hit"] is False
            assert d1["guardrail"]["rewritten"] is True
            assert d1["payload"]["sql"] == "SELECT * FROM orders LIMIT 1000"
            assert llm.calls == 1 and classifier.calls == 1

            r2 = await client.post("/v1/chat", json=body)
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["cache_hit"] is True
            assert d2["latency_ms"] < 50.0
            assert d2["payload"]["sql"] == "SELECT * FROM orders LIMIT 1000"
            assert llm.calls == 1 and classifier.calls == 1


def test_post_chat_bypasses_cache_at_nonzero_temp_and_skips_router_on_explicit_route() -> None:
    """temperature > 0 bypasses cache; explicit route bypasses LLM route classification."""
    raw_py = json.dumps({"code": "def f(x):\n    return x + 1", "summary": "Adds one."})
    app, classifier, llm = _build_test_app(raw_py, route="python_code")
    body = {
        "messages": [{"role": "user", "content": "Add one"}],
        "route": "python_code",
        "temperature": 0.5,
    }
    with TestClient(app) as client:
        assert client.post("/v1/chat", json=body).json()["cache_hit"] is False
        assert client.post("/v1/chat", json=body).json()["cache_hit"] is False
    assert classifier.calls == 0
    assert llm.calls == 2


def test_post_chat_blocks_dangerous_sql_and_python_without_caching() -> None:
    """Guardrail violations return HTTP 422 and are never stored in the L1 cache."""
    raw_drop = json.dumps(
        {"sql": "DROP TABLE users;", "tables_used": ["users"], "is_read_only": False}
    )
    sql_app, _, sql_llm = _build_test_app(raw_drop, route="sql_copilot")
    sql_body = {"messages": [{"role": "user", "content": "Delete users table"}]}

    with TestClient(sql_app) as client:
        r1 = client.post("/v1/chat", json=sql_body)
        r2 = client.post("/v1/chat", json=sql_body)
    assert r1.status_code == 422 and r1.json()["detail"]["error"] == "guardrail_blocked"
    assert r2.status_code == 422
    assert sql_llm.calls == 2

    raw_os = json.dumps({"code": "import os\nos.system('rm -rf /')", "summary": "Bad"})
    py_app, _, _ = _build_test_app(raw_os, route="python_code")
    with TestClient(py_app) as client:
        r_py = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "Run cmd"}], "route": "python_code"},
        )
    assert r_py.status_code == 422 and r_py.json()["detail"]["error"] == "guardrail_blocked"


def test_post_chat_returns_502_on_invalid_upstream_json() -> None:
    """Schema-violating upstream output returns HTTP 502 instead of leaking a 500 traceback."""
    app, _, _ = _build_test_app("not valid json at all", route="sql_copilot")
    with TestClient(app) as client:
        resp = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 502
    assert "strict JSON contract" in resp.json()["detail"]


def test_post_chat_blocks_forged_read_only_sql_with_422() -> None:
    """Destructive SQL falsely marked is_read_only=True returns 422 guardrail_blocked, not 502."""
    forged = json.dumps(
        {
            "sql": 'DROP DATABASE IF EXISTS "default";',
            "tables_used": ["orders"],
            "is_read_only": True,
        }
    )
    app, _, _ = _build_test_app(forged, route="sql_copilot")
    with TestClient(app) as client:
        payload = {
            "messages": [{"role": "user", "content": "drop db"}],
            "route": "sql_copilot",
            "temperature": 0.0,
        }
        resp = client.post("/v1/chat", json=payload)
        assert resp.status_code == 422
        assert resp.json()["detail"]["error"] == "guardrail_blocked"
        assert "write/DDL keywords" in resp.json()["detail"]["reason"]
        # Blocked responses must not be cached.
        resp_second = client.post("/v1/chat", json=payload)
        assert resp_second.status_code == 422
        assert app.state.gateway.llm.calls == 2


def test_structured_output_kwargs_and_content_extraction() -> None:
    """vLLM uses `guided_json` (xgrammar) while Ollama uses `response_format` (GBNF)."""
    cfg, _ = load_routing_config()
    vllm_kw = build_structured_output_kwargs(cfg.providers["modal_vllm"], RouteDecision)
    ollama_kw = build_structured_output_kwargs(cfg.providers["ollama_local"], RouteDecision)

    assert "extra_body" in vllm_kw and "guided_json" in vllm_kw["extra_body"]
    assert ollama_kw["extra_body"] == {"reasoning_effort": "none"}
    assert "response_format" in ollama_kw
    assert ollama_kw["response_format"]["type"] == "json_schema"
    assert ollama_kw["response_format"]["json_schema"]["strict"] is True

    extracted = extract_message_text(
        [{"type": "text", "text": '```json\n{"route":"sql_copilot"}\n```'}]
    )
    assert extracted == '{"route":"sql_copilot"}'


def test_post_chat_shares_cache_between_explicit_and_auto_routes() -> None:
    """Two-stage lookup shares L1 cache bidirectionally between explicit and auto routes."""
    raw_sql = json.dumps(
        {"sql": "SELECT id FROM users", "tables_used": ["users"], "is_read_only": True}
    )
    msg = [{"role": "user", "content": "List user ids"}]

    app1, clf1, llm1 = _build_test_app(raw_sql, route="sql_copilot")
    with TestClient(app1) as client:
        r_explicit = client.post("/v1/chat", json={"messages": msg, "route": "sql_copilot"}).json()
        r_auto_1 = client.post("/v1/chat", json={"messages": msg, "route": "auto"}).json()
        r_auto_2 = client.post("/v1/chat", json={"messages": msg, "route": "auto"}).json()
    assert r_explicit["cache_hit"] is False
    assert r_auto_1["cache_hit"] is True
    assert r_auto_2["cache_hit"] is True
    assert llm1.calls == 1
    assert clf1.calls == 1  # Third call hits pre-router alias without calling classifier again.

    app2, clf2, llm2 = _build_test_app(raw_sql, route="sql_copilot")
    with TestClient(app2) as client:
        r_a = client.post("/v1/chat", json={"messages": msg, "route": "auto"}).json()
        r_e = client.post("/v1/chat", json={"messages": msg, "route": "sql_copilot"}).json()
    assert r_a["cache_hit"] is False
    assert r_e["cache_hit"] is True
    assert llm2.calls == 1
    assert clf2.calls == 1
