"""Async OpenAI-compatible LLM client, structured decoding, Prometheus metrics, and tracing."""

import logging
import time
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langsmith import traceable
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, SecretStr

from backend.core.routing import (
    CODE_FENCE_PATTERN,
    ProviderConfig,
    RoutingConfig,
    guess_route_heuristic,
    parse_route_decision,
    resolve_route_target,
    resolve_router_target,
)
from backend.models.chat import ChatMessage, RouteDecision, RouteName
from backend.models.contracts import PythonResponse, SQLResponse

logger = logging.getLogger(__name__)

SKILL_SCHEMA_MAP: dict[RouteName, type[SQLResponse] | type[PythonResponse]] = {
    "sql_copilot": SQLResponse,
    "python_code": PythonResponse,
}

GATEWAY_REQUESTS_TOTAL = Counter(
    "devdesk_gateway_requests_total",
    "Total requests handled by DevDesk-AI Gateway.",
    ["route", "provider", "status", "cache_hit"],
)
GATEWAY_LATENCY_SECONDS = Histogram(
    "devdesk_gateway_request_duration_seconds",
    "End-to-end Gateway request latency in seconds.",
    ["route", "cache_hit"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
LLM_CALL_DURATION_SECONDS = Histogram(
    "devdesk_llm_call_duration_seconds",
    "Upstream LLM invocation latency in seconds.",
    ["route", "provider", "model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
)
CACHE_EVENTS_TOTAL = Counter(
    "devdesk_cache_events_total",
    "L1 Redis/InMemory cache lookups by outcome.",
    ["outcome"],
)
GUARDRAIL_EVENTS_TOTAL = Counter(
    "devdesk_guardrail_events_total",
    "Safety guardrail outcomes by route.",
    ["route", "outcome"],
)


def build_structured_output_kwargs(
    provider: ProviderConfig,
    schema_cls: type[BaseModel],
) -> dict[str, Any]:
    """Select vLLM `xgrammar` (`guided_json`) or Ollama `llama.cpp` GBNF (`json_schema`)."""
    schema = schema_cls.model_json_schema()
    if provider.supports_guided_json:
        return {"extra_body": {"guided_json": schema}}
    return {
        # Disable Qwen3 <think> blocks on local Ollama so JSON fits max_tokens cleanly.
        "extra_body": {"reasoning_effort": "none"},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_cls.__name__,
                "schema": schema,
                "strict": True,
            },
        },
    }


def to_langchain_messages(
    system_prompt: str,
    messages: list[ChatMessage],
) -> list[BaseMessage]:
    """Prepend the authoritative system prompt and convert API messages for LangChain."""
    converted: list[BaseMessage] = [SystemMessage(content=system_prompt)]
    for msg in messages:
        if msg.role == "user":
            converted.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            converted.append(AIMessage(content=msg.content))
        # Incoming client system messages are ignored to enforce single-source prompt rules.
    return converted


def extract_message_text(content: Any) -> str:
    """Normalize `AIMessage.content` (str or multipart list) and strip optional code fences."""
    if isinstance(content, str):
        raw = content
    elif isinstance(content, list):
        parts = [
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ]
        raw = "".join(parts)
    else:
        raw = str(content)
    return CODE_FENCE_PATTERN.sub("", raw.strip()).strip()


def parse_skill_payload(
    route: RouteName,
    raw_text: str,
) -> SQLResponse | PythonResponse:
    """Validate raw JSON text against the route's strict Pydantic output contract."""
    schema_cls = SKILL_SCHEMA_MAP[route]
    return schema_cls.model_validate_json(extract_message_text(raw_text))


def build_chat_client(
    provider: ProviderConfig,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
) -> ChatOpenAI:
    """Create an async-capable OpenAI-compatible `ChatOpenAI` client for vLLM or Ollama."""
    return ChatOpenAI(
        model=model,
        base_url=provider.resolve_base_url(),
        api_key=SecretStr(provider.resolve_api_key()),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=provider.timeout_sec,
        max_retries=1,
    )


class LLMInvoker(Protocol):
    """Dependency-injection interface enabling zero-GPU offline tests for the gateway."""

    async def generate(
        self,
        *,
        route: RouteName,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> tuple[str, str, str]: ...


class LangChainLLMInvoker:
    """Async OpenAI-compatible invoker supporting Modal vLLM Multi-LoRA and Ollama local."""

    def __init__(
        self,
        routing_config: RoutingConfig,
        rendered_prompts: dict[RouteName, str],
        *,
        active_provider: str | None = None,
    ) -> None:
        self._config = routing_config
        self._prompts = rendered_prompts
        self._active_provider = active_provider

    @traceable(name="devdesk.invoke_route", run_type="llm")
    async def generate(
        self,
        *,
        route: RouteName,
        messages: list[ChatMessage],
        temperature: float,
        max_tokens: int | None,
    ) -> tuple[str, str, str]:
        """Resolve route target, call `await client.ainvoke(...)`, and return raw JSON text."""
        spec = self._config.routes[route]
        provider_name, provider, effective_model = resolve_route_target(
            self._config,
            route,
            active_provider=self._active_provider,
        )
        effective_max_tokens = max_tokens if max_tokens is not None else spec.max_tokens
        client = build_chat_client(
            provider,
            model=effective_model,
            temperature=temperature,
            max_tokens=effective_max_tokens,
        )
        lc_messages = to_langchain_messages(self._prompts[route], messages)
        structured_kwargs = build_structured_output_kwargs(provider, SKILL_SCHEMA_MAP[route])

        t0 = time.monotonic()
        reply = await client.ainvoke(lc_messages, **structured_kwargs)
        LLM_CALL_DURATION_SECONDS.labels(
            route=route,
            provider=provider_name,
            model=effective_model,
        ).observe(time.monotonic() - t0)
        return provider_name, effective_model, extract_message_text(reply.content)


class LLMRouteClassifier:
    """Zero-shot LLM route classifier using `RouteDecision` grammar decoding with safe fallback."""

    def __init__(
        self,
        routing_config: RoutingConfig,
        *,
        active_provider: str | None = None,
    ) -> None:
        self._config = routing_config
        self._active_provider = active_provider

    @traceable(name="devdesk.classify_route", run_type="llm")
    async def classify(self, messages: list[ChatMessage]) -> RouteName:
        """Classify messages via LLM grammar decoding, falling back to heuristic on error."""
        provider_name, provider, effective_model = resolve_router_target(
            self._config,
            active_provider=self._active_provider,
        )
        client = build_chat_client(
            provider,
            model=effective_model,
            temperature=self._config.router.temperature,
            max_tokens=self._config.router.max_tokens,
        )
        lc_messages = to_langchain_messages(self._config.router.system_prompt, messages)
        structured_kwargs = build_structured_output_kwargs(provider, RouteDecision)

        t0 = time.monotonic()
        try:
            reply = await client.ainvoke(lc_messages, **structured_kwargs)
        except Exception as exc:
            logger.warning("LLM router call failed (falling back to heuristic): %s", exc)
            return guess_route_heuristic(messages, default_route=self._config.router.default_route)

        LLM_CALL_DURATION_SECONDS.labels(
            route="router",
            provider=provider_name,
            model=effective_model,
        ).observe(time.monotonic() - t0)
        raw_text = extract_message_text(reply.content)
        return parse_route_decision(
            raw_text,
            messages=messages,
            default_route=self._config.router.default_route,
        )
