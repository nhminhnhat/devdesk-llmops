"""Fail-fast routing configuration, target resolution, and RouteClassifier Protocol."""

import os
import re
from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from backend.core.config import (
    DEFAULT_ROUTING_CONFIG_PATH,
    load_prompt_config,
    render_system_prompt,
    resolve_repo_path,
)
from backend.models.chat import ChatMessage, RouteDecision, RouteName

SQL_SIGNAL_PATTERN = re.compile(
    r"(<schema>|\bCREATE\s+TABLE\b|\bSELECT\b.+\bFROM\b|\bGROUP\s+BY\b|\bJOIN\b|\bSQL\b)",
    re.IGNORECASE | re.DOTALL,
)
CODE_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class ProviderConfig(BaseModel):
    """OpenAI-compatible backend provider definition (never stores raw secrets)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["openai_compatible"] = "openai_compatible"
    base_url_env: str = Field(..., min_length=1)
    default_base_url: str = Field(..., min_length=1)
    api_key_env: str = Field(..., min_length=1)
    default_api_key: str = "EMPTY"
    supports_guided_json: bool = True
    model_override: str | None = None
    timeout_sec: float = Field(default=60.0, gt=0.0)

    def resolve_base_url(self) -> str:
        raw = os.getenv(self.base_url_env)
        return raw.strip() if raw and raw.strip() else self.default_base_url

    def resolve_api_key(self) -> str:
        raw = os.getenv(self.api_key_env)
        return raw.strip() if raw and raw.strip() else self.default_api_key


class RouterConfig(BaseModel):
    """Zero-shot 3A LLM router configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=32, ge=1, le=256)
    default_route: RouteName = "python_code"
    system_prompt: str = Field(..., min_length=1)


class RouteSpec(BaseModel):
    """Execution parameters for a single copilot skill route."""

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    prompt_skill: str = Field(..., min_length=1)
    response_schema: Literal["SQLResponse", "PythonResponse"]
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    description: str = ""


class RoutingConfig(BaseModel):
    """Top-level `configs/routing_config.yaml` schema with fail-fast cross-reference checks."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(..., min_length=1)
    prompt_config_file: str = Field(..., min_length=1)
    default_provider: str = Field(..., min_length=1)
    providers: dict[str, ProviderConfig] = Field(..., min_length=1)
    router: RouterConfig
    routes: dict[RouteName, RouteSpec] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_cross_references(self) -> "RoutingConfig":
        """Fail fast at startup if any route or router references an undefined provider/route."""
        if self.default_provider not in self.providers:
            raise ValueError(
                f"default_provider '{self.default_provider}' is not defined in providers."
            )
        if self.router.provider not in self.providers:
            raise ValueError(
                f"router.provider '{self.router.provider}' is not defined in providers."
            )
        if self.router.default_route not in self.routes:
            raise ValueError(
                f"router.default_route '{self.router.default_route}' is not defined in routes."
            )
        for route_name, spec in self.routes.items():
            if spec.provider not in self.providers:
                raise ValueError(
                    f"Route '{route_name}' references unknown provider '{spec.provider}'."
                )
        return self


def load_routing_config(
    path: str | Path = DEFAULT_ROUTING_CONFIG_PATH,
) -> tuple[RoutingConfig, dict[RouteName, str]]:
    """Load `routing_config.yaml`, verify prompt skills exist, and render 5-block prompts."""
    resolved = resolve_repo_path(path)
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    config = RoutingConfig.model_validate(raw)

    prompts_doc = load_prompt_config(config.prompt_config_file)
    skills = prompts_doc.get("skills", {})
    rendered_prompts: dict[RouteName, str] = {}
    for route_name, spec in config.routes.items():
        if spec.prompt_skill not in skills:
            raise ValueError(
                f"Route '{route_name}' references unknown prompt_skill '{spec.prompt_skill}' "
                f"in '{config.prompt_config_file}'."
            )
        rendered_prompts[route_name] = render_system_prompt(skills[spec.prompt_skill])
    return config, rendered_prompts


def resolve_route_target(
    config: RoutingConfig,
    route_name: RouteName,
    *,
    active_provider: str | None = None,
) -> tuple[str, ProviderConfig, str]:
    """Return `(provider_name, ProviderConfig, effective_model)` for a skill route."""
    spec = config.routes[route_name]
    provider_name = active_provider or spec.provider
    if provider_name not in config.providers:
        raise ValueError(f"Unknown active_provider '{provider_name}'.")
    provider = config.providers[provider_name]
    effective_model = provider.model_override or spec.model
    return provider_name, provider, effective_model


def resolve_router_target(
    config: RoutingConfig,
    *,
    active_provider: str | None = None,
) -> tuple[str, ProviderConfig, str]:
    """Return `(provider_name, ProviderConfig, effective_model)` for the 3A LLM router."""
    provider_name = active_provider or config.router.provider
    if provider_name not in config.providers:
        raise ValueError(f"Unknown active_provider '{provider_name}'.")
    provider = config.providers[provider_name]
    effective_model = provider.model_override or config.router.model
    return provider_name, provider, effective_model


def guess_route_heuristic(
    messages: list[ChatMessage],
    *,
    default_route: RouteName = "python_code",
) -> RouteName:
    """Fast deterministic fallback classifier based on explicit SQL/schema markers."""
    combined = "\n".join(msg.content for msg in messages if msg.role == "user")
    if SQL_SIGNAL_PATTERN.search(combined):
        return "sql_copilot"
    return default_route


def parse_route_decision(
    raw_text: str,
    *,
    messages: list[ChatMessage],
    default_route: RouteName = "python_code",
) -> RouteName:
    """Parse strict `RouteDecision` JSON from LLM output with graceful fallback."""
    cleaned = CODE_FENCE_PATTERN.sub("", raw_text.strip()).strip()
    try:
        return RouteDecision.model_validate_json(cleaned).route
    except ValidationError:
        return guess_route_heuristic(messages, default_route=default_route)


class RouteClassifier(Protocol):
    """Dependency-injection interface shared by 3A LLM, 3B ONNX, and offline test routers."""

    async def classify(self, messages: list[ChatMessage]) -> RouteName: ...


class StaticRouteClassifier:
    """Always returns a fixed route (useful for deterministic unit tests)."""

    def __init__(self, route: RouteName) -> None:
        self._route: RouteName = route

    async def classify(self, messages: list[ChatMessage]) -> RouteName:
        return self._route


class HeuristicRouteClassifier:
    """Zero-cost offline classifier for local smoke tests without an LLM router call."""

    def __init__(self, default_route: RouteName = "python_code") -> None:
        self._default_route: RouteName = default_route

    async def classify(self, messages: list[ChatMessage]) -> RouteName:
        return guess_route_heuristic(messages, default_route=self._default_route)
