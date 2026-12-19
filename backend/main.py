"""FastAPI application factory with lazy lifespan initialization, `/health`, and `/metrics`."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.api.chat import GatewayService
from backend.api.chat import router as chat_router
from backend.api.llm import LangChainLLMInvoker, LLMRouteClassifier
from backend.core.cache import create_cache_backend
from backend.core.config import GatewaySettings, load_settings
from backend.core.routing import load_routing_config


def build_default_gateway(settings: GatewaySettings | None = None) -> GatewayService:
    """Assemble the production/local gateway graph with fail-fast YAML loading."""
    cfg = settings or load_settings(load_env_file=True)
    routing_config, rendered_prompts = load_routing_config(cfg.routing_config_path)
    cache = create_cache_backend(cfg)
    llm = LangChainLLMInvoker(
        routing_config,
        rendered_prompts,
        active_provider=cfg.active_provider,
    )
    classifier = LLMRouteClassifier(
        routing_config,
        active_provider=cfg.active_provider,
    )
    return GatewayService(
        settings=cfg,
        routing_config=routing_config,
        rendered_prompts=rendered_prompts,
        cache=cache,
        classifier=classifier,
        llm=llm,
    )


def create_app(
    *,
    gateway: GatewayService | None = None,
    settings: GatewaySettings | None = None,
) -> FastAPI:
    """Create a FastAPI app with optional injected `GatewayService` for offline tests."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Initialize lazily inside lifespan so importing backend.main stays side-effect free.
        active_gateway = gateway if gateway is not None else build_default_gateway(settings)
        app.state.gateway = active_gateway
        try:
            yield
        finally:
            await active_gateway.cache.aclose()

    application = FastAPI(
        title="DevDesk-AI Gateway",
        version="0.1.0",
        description="Async FastAPI gateway for Private SQL & Python Code Copilot.",
        lifespan=lifespan,
    )
    application.include_router(chat_router)

    @application.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        gw: GatewayService = application.state.gateway
        return {
            "status": "ok",
            "app": gw.settings.app_name,
            "version": gw.settings.app_version,
            "active_provider": gw.settings.active_provider or gw.routing_config.default_provider,
            "cache_backend": type(gw.cache).__name__,
            "cache_namespace": gw.settings.cache_namespace,
        }

    @application.get("/metrics", tags=["ops"])
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return application


app = create_app()
