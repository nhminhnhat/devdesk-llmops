"""Centralized gateway settings and prompt-template loader (zero Train-Serve Skew)."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPTS_PATH = REPO_ROOT / "configs/prompts.yaml"
DEFAULT_ROUTING_CONFIG_PATH = REPO_ROOT / "configs/routing_config.yaml"

CacheBackendName = Literal["memory", "redis", "null"]


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve relative config paths against REPO_ROOT so CWD changes never break loading."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (REPO_ROOT / candidate).resolve()


def _parse_bool(value: str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class GatewaySettings(BaseModel):
    """Runtime configuration for the FastAPI gateway, loaded from environment variables."""

    model_config = ConfigDict(extra="forbid")

    app_name: str = "DevDesk-AI Gateway"
    app_version: str = "0.1.0"
    routing_config_path: Path = DEFAULT_ROUTING_CONFIG_PATH
    active_provider: str | None = None
    cache_backend: CacheBackendName = "memory"
    cache_namespace: str = "devdesk:v1:lora-v2"
    cache_ttl_sec: int = Field(default=3600, ge=0)
    redis_url: str = "redis://127.0.0.1:6379/0"
    sql_default_row_limit: int = Field(default=1000, ge=0)
    langsmith_tracing: bool = False
    langsmith_project: str = "devdesk-ai"
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)


def load_settings(*, load_env_file: bool = True) -> GatewaySettings:
    """Build GatewaySettings from process env (optionally loading repo `.env` first)."""
    if load_env_file:
        # Never override explicit environment variables set by K8s, CI, or pytest.
        load_dotenv(REPO_ROOT / ".env", override=False)

    raw_routing_path = os.getenv("DEVDESK_ROUTING_CONFIG")
    raw_provider = os.getenv("DEVDESK_ACTIVE_PROVIDER")
    active_provider = raw_provider.strip() if raw_provider and raw_provider.strip() else None

    return GatewaySettings(
        routing_config_path=(
            resolve_repo_path(raw_routing_path)
            if raw_routing_path
            else DEFAULT_ROUTING_CONFIG_PATH
        ),
        active_provider=active_provider,
        cache_backend=os.getenv("DEVDESK_CACHE_BACKEND", "memory").strip().lower(),  # type: ignore[arg-type]
        cache_namespace=os.getenv("DEVDESK_CACHE_NAMESPACE", "devdesk:v1:lora-v2").strip(),
        cache_ttl_sec=int(os.getenv("DEVDESK_CACHE_TTL_SEC", "3600")),
        redis_url=os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0").strip(),
        sql_default_row_limit=int(os.getenv("DEVDESK_SQL_ROW_LIMIT", "1000")),
        langsmith_tracing=_parse_bool(os.getenv("LANGSMITH_TRACING"), default=False),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "devdesk-ai").strip(),
        host=os.getenv("DEVDESK_GATEWAY_HOST", "0.0.0.0").strip(),
        port=int(os.getenv("DEVDESK_GATEWAY_PORT", "8080")),
    )


@lru_cache(maxsize=1)
def get_settings() -> GatewaySettings:
    """Return cached process-wide GatewaySettings (call `.cache_clear()` in tests if needed)."""
    return load_settings(load_env_file=True)


def load_prompt_config(path: str | Path = DEFAULT_PROMPTS_PATH) -> dict[str, Any]:
    """Load `configs/prompts.yaml` (Single Source of Truth for train, eval, and serving)."""
    resolved = resolve_repo_path(path)
    return yaml.safe_load(resolved.read_text(encoding="utf-8"))


def render_system_prompt(skill_cfg: dict[str, Any]) -> str:
    """Assemble the 5-block system prompt (ROLE/CONTEXT/RULES/FORBID/OUTPUT_SCHEMA)."""
    rules_block = "\n".join(f"- {rule}" for rule in skill_cfg["rules"])
    forbid_block = "\n".join(f"- {item}" for item in skill_cfg["forbid"])
    return (
        f"[ROLE]\n{skill_cfg['role'].strip()}\n\n"
        f"[CONTEXT]\n{skill_cfg['context'].strip()}\n\n"
        f"[RULES]\n{rules_block}\n\n"
        f"[FORBID]\n{forbid_block}\n\n"
        f"[OUTPUT_SCHEMA]\n{skill_cfg['output_schema'].strip()}"
    )
