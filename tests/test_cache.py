"""Offline unit tests for `backend/core/cache.py` SHA-256 POST keys and cache backends."""

import pytest

from backend.core import cache as cache_mod
from backend.core.cache import (
    InMemoryCacheBackend,
    NullCacheBackend,
    RedisCacheBackend,
    build_post_cache_key,
    is_cacheable_request,
)
from backend.models.chat import ChatMessage, ChatRequest


def _make_request(
    content: str = "SELECT * FROM users",
    *,
    route: str = "sql_copilot",
    temperature: float = 0.0,
    max_tokens: int | None = None,
    stream: bool = False,
) -> ChatRequest:
    return ChatRequest(
        messages=[ChatMessage(role="user", content=content)],
        route=route,  # type: ignore[arg-type]
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
    )


def test_build_post_cache_key_determinism_and_namespace() -> None:
    """Normalize outer whitespace while isolating keys across namespace, route, and max_tokens."""
    r1 = _make_request("SELECT * FROM users")
    r2 = _make_request("  SELECT * FROM users  ")
    r_tok = _make_request("SELECT * FROM users", max_tokens=256)

    k1 = build_post_cache_key(r1, namespace="devdesk:v1:lora-v2", resolved_route="sql_copilot")
    k2 = build_post_cache_key(r2, namespace="devdesk:v1:lora-v2", resolved_route="sql_copilot")
    k_v3 = build_post_cache_key(r1, namespace="devdesk:v1:lora-v3", resolved_route="sql_copilot")
    k_py = build_post_cache_key(r1, namespace="devdesk:v1:lora-v2", resolved_route="python_code")
    k_tok = build_post_cache_key(
        r_tok, namespace="devdesk:v1:lora-v2", resolved_route="sql_copilot"
    )

    assert k1 is not None and k1 == k2
    assert k1.startswith("devdesk:v1:lora-v2:chat:")
    assert len({k1, k_v3, k_py, k_tok}) == 4


def test_build_post_cache_key_preserves_case_and_indentation() -> None:
    """Never lowercase or collapse internal whitespace (SQL literals and Python indentation)."""
    r_upper = _make_request("WHERE status = 'PAID'")
    r_lower = _make_request("WHERE status = 'paid'")
    r_ind_a = _make_request("if ok:\n    return 1\nreturn 2", route="python_code")
    r_ind_b = _make_request("if ok:\n    return 1\n    return 2", route="python_code")

    k_upper = build_post_cache_key(r_upper, namespace="ns")
    k_lower = build_post_cache_key(r_lower, namespace="ns")
    k_a = build_post_cache_key(r_ind_a, namespace="ns")
    k_b = build_post_cache_key(r_ind_b, namespace="ns")

    assert k_upper != k_lower
    assert k_a != k_b


def test_build_post_cache_key_bypasses_non_deterministic_or_stream() -> None:
    """Bypass L1 JSON cache whenever temperature > 0 or SSE streaming is requested."""
    r_temp = _make_request(temperature=0.4)
    r_stream = _make_request(stream=True)
    assert not is_cacheable_request(r_temp)
    assert not is_cacheable_request(r_stream)
    assert build_post_cache_key(r_temp, namespace="ns") is None
    assert build_post_cache_key(r_stream, namespace="ns") is None


@pytest.mark.asyncio
async def test_in_memory_cache_lru_and_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Evict least-recently-used entry, skip ttl=0, and expire strictly via time.monotonic."""
    fake_now = [100.0]
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: fake_now[0])

    mem = InMemoryCacheBackend(max_entries=2)
    await mem.set("a", "1", ttl_sec=60)
    await mem.set("b", "2", ttl_sec=60)
    assert await mem.get("a") == "1"  # 'a' becomes newest, 'b' oldest.
    await mem.set("c", "3", ttl_sec=60)
    assert await mem.get("b") is None
    assert await mem.get("a") == "1"
    assert await mem.get("c") == "3"

    await mem.set("skip", "v", ttl_sec=0)
    assert await mem.get("skip") is None

    fake_now[0] = 161.0
    assert await mem.get("a") is None
    await mem.aclose()


@pytest.mark.asyncio
async def test_null_cache_backend_noop() -> None:
    """NullCacheBackend always misses and accepts writes silently."""
    null_cache = NullCacheBackend()
    await null_cache.set("k", "v", ttl_sec=60)
    assert await null_cache.get("k") is None
    await null_cache.aclose()


@pytest.mark.asyncio
async def test_redis_cache_fails_open_on_closed_port() -> None:
    """Unreachable Redis returns None and ignores SET instead of raising HTTP 500."""
    rdb = RedisCacheBackend("redis://127.0.0.1:63999/0", socket_timeout_sec=0.1)
    assert await rdb.get("devdesk:v1:lora-v2:chat:missing") is None
    await rdb.set("devdesk:v1:lora-v2:chat:missing", '{"ok":true}', ttl_sec=60)
    await rdb.aclose()
