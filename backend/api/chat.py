"""Async FastAPI gateway orchestration and `/v1/chat`, `/v1/routes` endpoints."""

import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ValidationError

from backend.api.llm import (
    CACHE_EVENTS_TOTAL,
    GATEWAY_LATENCY_SECONDS,
    GATEWAY_REQUESTS_TOTAL,
    GUARDRAIL_EVENTS_TOTAL,
    LLMInvoker,
    parse_skill_payload,
)
from backend.core.cache import CacheBackend, build_post_cache_key
from backend.core.config import GatewaySettings
from backend.core.guardrails import apply_guardrails
from backend.core.routing import RouteClassifier, RoutingConfig, resolve_route_target
from backend.models.chat import ChatRequest, ChatResponse, RouteName

router = APIRouter(prefix="/v1", tags=["gateway"])


class GatewayService:
    """Coordinate cache lookup, routing, async LLM invocation, guardrails, and metrics."""

    def __init__(
        self,
        *,
        settings: GatewaySettings,
        routing_config: RoutingConfig,
        rendered_prompts: dict[RouteName, str],
        cache: CacheBackend,
        classifier: RouteClassifier,
        llm: LLMInvoker,
    ) -> None:
        self.settings = settings
        self.routing_config = routing_config
        self.rendered_prompts = rendered_prompts
        self.cache = cache
        self.classifier = classifier
        self.llm = llm

    async def _get_cached_response(self, cache_key: str, t0: float) -> ChatResponse | None:
        cached_json = await self.cache.get(cache_key)
        if cached_json is None:
            return None

        try:
            cached = ChatResponse.model_validate_json(cached_json)
        except ValidationError:
            return None

        elapsed_sec = time.monotonic() - t0
        CACHE_EVENTS_TOTAL.labels(outcome="hit").inc()
        GATEWAY_REQUESTS_TOTAL.labels(
            route=cached.route,
            provider=cached.provider,
            status="ok",
            cache_hit="true",
        ).inc()
        GATEWAY_LATENCY_SECONDS.labels(route=cached.route, cache_hit="true").observe(elapsed_sec)
        return cached.model_copy(
            update={"cache_hit": True, "latency_ms": round(elapsed_sec * 1000, 2)}
        )

    async def _store_cache_keys(
        self,
        raw_payload: str,
        *,
        req_key: str | None,
        resolved_key: str | None,
    ) -> None:
        if resolved_key is None:
            return
        await self.cache.set(resolved_key, raw_payload, ttl_sec=self.settings.cache_ttl_sec)
        # Write the request key alias so future `route="auto"` calls hit before the router.
        if req_key is not None and req_key != resolved_key:
            await self.cache.set(req_key, raw_payload, ttl_sec=self.settings.cache_ttl_sec)

    async def handle_chat(self, request: ChatRequest) -> ChatResponse:
        """Process one `POST /v1/chat` request end-to-end with two-stage L1 cache sharing."""
        t0 = time.monotonic()
        fixed_route = None if request.route == "auto" else request.route
        req_key = build_post_cache_key(
            request,
            namespace=self.settings.cache_namespace,
            resolved_route=fixed_route,
        )
        if req_key is None:
            CACHE_EVENTS_TOTAL.labels(outcome="bypass").inc()
        else:
            cached = await self._get_cached_response(req_key, t0)
            if cached is not None:
                return cached

        resolved_route: RouteName = (
            fixed_route if fixed_route is not None else await self.classifier.classify(
                request.messages
            )
        )
        resolved_key = (
            None
            if req_key is None
            else (
                req_key
                if fixed_route is not None
                else build_post_cache_key(
                    request,
                    namespace=self.settings.cache_namespace,
                    resolved_route=resolved_route,
                )
            )
        )
        if resolved_key is not None and resolved_key != req_key:
            cached = await self._get_cached_response(resolved_key, t0)
            if cached is not None:
                if req_key is not None:
                    await self.cache.set(
                        req_key, cached.model_dump_json(), ttl_sec=self.settings.cache_ttl_sec
                    )
                return cached
        if req_key is not None:
            CACHE_EVENTS_TOTAL.labels(outcome="miss").inc()

        provider_name, model_name, raw_text = await self._invoke_upstream(resolved_route, request)
        parsed = self._parse_contract(resolved_route, provider_name, raw_text)
        safe_payload, report = apply_guardrails(
            resolved_route,
            parsed,
            default_row_limit=self.settings.sql_default_row_limit,
        )
        if not report.passed:
            GUARDRAIL_EVENTS_TOTAL.labels(route=resolved_route, outcome="blocked").inc()
            GATEWAY_REQUESTS_TOTAL.labels(
                route=resolved_route,
                provider=provider_name,
                status="blocked",
                cache_hit="false",
            ).inc()
            # Never cache guardrail-blocked responses.
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "guardrail_blocked",
                    "route": resolved_route,
                    "reason": report.blocked_reason,
                },
            )

        GUARDRAIL_EVENTS_TOTAL.labels(
            route=resolved_route,
            outcome="rewritten" if report.rewritten else "passed",
        ).inc()

        elapsed_sec = time.monotonic() - t0
        response = ChatResponse(
            route=resolved_route,
            provider=provider_name,
            model=model_name,
            payload=safe_payload,
            cache_hit=False,
            cache_namespace=self.settings.cache_namespace,
            latency_ms=round(elapsed_sec * 1000, 2),
            guardrail=report,
        )
        await self._store_cache_keys(
            response.model_dump_json(),
            req_key=req_key,
            resolved_key=resolved_key,
        )

        GATEWAY_REQUESTS_TOTAL.labels(
            route=resolved_route,
            provider=provider_name,
            status="ok",
            cache_hit="false",
        ).inc()
        GATEWAY_LATENCY_SECONDS.labels(route=resolved_route, cache_hit="false").observe(elapsed_sec)
        return response

    async def _invoke_upstream(
        self,
        route: RouteName,
        request: ChatRequest,
    ) -> tuple[str, str, str]:
        try:
            return await self.llm.generate(
                route=route,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as exc:
            provider_name = (
                self.settings.active_provider or self.routing_config.routes[route].provider
            )
            GATEWAY_REQUESTS_TOTAL.labels(
                route=route,
                provider=provider_name,
                status="upstream_error",
                cache_hit="false",
            ).inc()
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LLM call failed: {exc}",
            ) from exc

    def _parse_contract(
        self,
        route: RouteName,
        provider_name: str,
        raw_text: str,
    ):
        try:
            return parse_skill_payload(route, raw_text)
        except ValidationError as exc:
            messages = [str(err.get("msg", err)) for err in exc.errors()]
            # Reclassify forged is_read_only=True write/multi-statement SQL as a 422 policy block.
            if route == "sql_copilot" and any(
                marker in msg
                for msg in messages
                for marker in ("write/DDL keywords", "single statement")
            ):
                GUARDRAIL_EVENTS_TOTAL.labels(route=route, outcome="blocked").inc()
                GATEWAY_REQUESTS_TOTAL.labels(
                    route=route,
                    provider=provider_name,
                    status="blocked",
                    cache_hit="false",
                ).inc()
                raise HTTPException(
                    status_code=422,
                    detail={
                        "error": "guardrail_blocked",
                        "route": route,
                        "reason": "; ".join(messages),
                    },
                ) from exc
            GATEWAY_REQUESTS_TOTAL.labels(
                route=route,
                provider=provider_name,
                status="invalid_json",
                cache_hit="false",
            ).inc()
            raise HTTPException(
                status_code=502,
                detail=f"Upstream LLM output violated strict JSON contract: {'; '.join(messages)}",
            ) from exc

    def describe_routes(self) -> dict[str, Any]:
        """Expose resolved route targets and active cache settings for operational debugging."""
        routes_info: dict[str, Any] = {}
        for route_name, spec in self.routing_config.routes.items():
            provider_name, provider, effective_model = resolve_route_target(
                self.routing_config,
                route_name,
                active_provider=self.settings.active_provider,
            )
            routes_info[route_name] = {
                "provider": provider_name,
                "model": effective_model,
                "supports_guided_json": provider.supports_guided_json,
                "max_tokens": spec.max_tokens,
                "response_schema": spec.response_schema,
                "description": spec.description,
            }
        active_provider = self.settings.active_provider or self.routing_config.default_provider
        return {
            "version": self.routing_config.version,
            "active_provider": active_provider,
            "cache_backend": type(self.cache).__name__,
            "cache_namespace": self.settings.cache_namespace,
            "sql_default_row_limit": self.settings.sql_default_row_limit,
            "routes": routes_info,
        }


def get_gateway_service(request: Request) -> GatewayService:
    """FastAPI dependency returning the live `GatewayService` attached during lifespan."""
    return request.app.state.gateway


@router.post("/chat", response_model=ChatResponse)
async def post_chat(
    payload: ChatRequest,
    gateway: GatewayService = Depends(get_gateway_service),  # noqa: B008
) -> ChatResponse:
    """Handle SQL and Python Copilot requests with caching, routing, and safety guardrails."""
    return await gateway.handle_chat(payload)


@router.get("/routes")
async def get_routes(
    gateway: GatewayService = Depends(get_gateway_service),  # noqa: B008
) -> dict[str, Any]:
    """Return active routing targets and cache configuration (no secrets)."""
    return gateway.describe_routes()
