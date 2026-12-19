"""Pydantic V2 request, routing, guardrail, and response schemas for the FastAPI gateway."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.models.contracts import PythonResponse, SQLResponse

RouteName = Literal["sql_copilot", "python_code"]
RequestedRoute = Literal["auto", "sql_copilot", "python_code"]


class ChatMessage(BaseModel):
    """Single OpenAI-compatible chat message."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1)

    @field_validator("content")
    @classmethod
    def validate_content_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message content must not be empty.")
        return cleaned


class ChatRequest(BaseModel):
    """Incoming `POST /v1/chat` payload."""

    model_config = ConfigDict(extra="forbid")

    messages: list[ChatMessage] = Field(..., min_length=1)
    route: RequestedRoute = "auto"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    stream: bool = False

    @field_validator("messages")
    @classmethod
    def validate_has_user_message(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        # Fail fast at HTTP 422 before spending router or GPU budget on system-only inputs.
        if not any(msg.role == "user" for msg in value):
            raise ValueError("ChatRequest must contain at least one 'user' message.")
        return value


class RouteDecision(BaseModel):
    """Strict JSON schema used with vLLM `guided_json` for zero-shot 3A routing."""

    model_config = ConfigDict(extra="forbid")

    route: RouteName


class GuardrailReport(BaseModel):
    """Outcome of SQL safety / Python AST guardrails attached to each response."""

    model_config = ConfigDict(extra="forbid")

    passed: bool = True
    blocked_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
    rewritten: bool = False


class ChatResponse(BaseModel):
    """Structured `POST /v1/chat` response carrying a validated skill payload."""

    model_config = ConfigDict(extra="forbid")

    route: RouteName
    provider: str
    model: str
    payload: SQLResponse | PythonResponse
    cache_hit: bool = False
    cache_namespace: str
    latency_ms: float = Field(default=0.0, ge=0.0)
    guardrail: GuardrailReport = Field(default_factory=GuardrailReport)
