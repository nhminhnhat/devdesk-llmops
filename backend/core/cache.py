"""Async L1 response cache with POST key hashing, namespace invalidation, and Protocol DI."""

import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Protocol

from redis import asyncio as aioredis
from redis.exceptions import RedisError

from backend.core.config import GatewaySettings
from backend.models.chat import ChatRequest

logger = logging.getLogger(__name__)


def is_cacheable_request(request: ChatRequest) -> bool:
    """Return True only for deterministic, non-streaming requests."""
    return request.temperature == 0.0 and not request.stream


def build_post_cache_key(
    request: ChatRequest,
    *,
    namespace: str,
    resolved_route: str | None = None,
) -> str | None:
    """Build a deterministic SHA-256 cache key for `POST /v1/chat`, or None to bypass cache."""
    if not is_cacheable_request(request):
        return None
    payload = {
        "route": resolved_route or request.route,
        "max_tokens": request.max_tokens,
        "messages": [
            {"role": msg.role, "content": msg.content.strip()}
            for msg in request.messages
        ],
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return f"{namespace}:chat:{digest}"


class CacheBackend(Protocol):
    """Async cache interface enabling zero-Redis offline pytest and Redis in production."""

    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, *, ttl_sec: int) -> None: ...

    async def aclose(self) -> None: ...


class NullCacheBackend:
    """No-op backend used when caching is explicitly disabled."""

    async def get(self, key: str) -> str | None:
        return None

    async def set(self, key: str, value: str, *, ttl_sec: int) -> None:
        return None

    async def aclose(self) -> None:
        return None


class InMemoryCacheBackend:
    """Bounded async-compatible in-memory LRU cache with monotonic TTL expiry for offline tests."""

    def __init__(self, *, max_entries: int = 512) -> None:
        self._max_entries = max_entries
        self._store: OrderedDict[str, tuple[str, float | None]] = OrderedDict()

    async def get(self, key: str) -> str | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at is not None and time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return value

    async def set(self, key: str, value: str, *, ttl_sec: int) -> None:
        if ttl_sec <= 0:
            return
        expires_at = time.monotonic() + ttl_sec
        self._store[key] = (value, expires_at)
        self._store.move_to_end(key)
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)

    async def aclose(self) -> None:
        self._store.clear()


class RedisCacheBackend:
    """Fail-open async Redis cache built directly on `redis.asyncio` (no HTTP GET-only wrapper)."""

    def __init__(
        self,
        redis_url: str,
        *,
        socket_timeout_sec: float = 0.5,
    ) -> None:
        self._client = aioredis.from_url(
            redis_url,
            decode_responses=True,
            socket_connect_timeout=socket_timeout_sec,
            socket_timeout=socket_timeout_sec,
        )

    async def get(self, key: str) -> str | None:
        try:
            return await self._client.get(key)
        except (RedisError, OSError, TimeoutError) as exc:
            # Fail open on Redis hiccups so transient cache errors never return HTTP 500.
            logger.warning("Redis cache GET failed (fail-open miss): %s", exc)
            return None

    async def set(self, key: str, value: str, *, ttl_sec: int) -> None:
        if ttl_sec <= 0:
            return
        try:
            await self._client.set(key, value, ex=ttl_sec)
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis cache SET failed (ignored): %s", exc)

    async def aclose(self) -> None:
        await self._client.aclose()


def create_cache_backend(settings: GatewaySettings) -> CacheBackend:
    """Instantiate the configured cache backend (`memory`, `redis`, or `null`)."""
    if settings.cache_backend == "null":
        return NullCacheBackend()
    if settings.cache_backend == "memory":
        return InMemoryCacheBackend()
    if settings.cache_backend == "redis":
        return RedisCacheBackend(settings.redis_url)
    raise ValueError(f"Unsupported cache_backend: '{settings.cache_backend}'")
