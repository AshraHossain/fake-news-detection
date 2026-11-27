"""Pure security primitives: timing-safe auth, sliding-window rate limiter, and OWASP headers."""

from __future__ import annotations

import hmac
import time
from collections import deque
from collections.abc import Callable
from types import MappingProxyType

OWASP_BASE_HEADERS: MappingProxyType[str, str] = MappingProxyType(
    {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Cache-Control": "no-store",
    }
)

API_CSP = "default-src 'none'; frame-ancestors 'none'"
UI_CSP = (
    "default-src 'self'; "
    "style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; "
    "connect-src 'self'; "
    "frame-ancestors 'none'"
)


def verify_token(presented: str | None, expected: str) -> bool:
    """Constant-time token comparison that always fails closed on empty values."""
    if not presented or not expected:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def extract_presented_token(
    api_key_header: str | None, authorization_header: str | None
) -> str | None:
    """Extract token from `X-API-Key` or `Authorization: Bearer <token>`."""
    if api_key_header:
        return api_key_header.strip()
    if authorization_header:
        prefix = "bearer "
        stripped = authorization_header.strip()
        if stripped.lower().startswith(prefix):
            return stripped[len(prefix) :].strip()
    return None


def is_json_content_type(content_type: str | None) -> bool:
    """Return True if the Content-Type media type is `application/json`."""
    if not content_type:
        return False
    media_type = content_type.split(";", 1)[0].strip().lower()
    return media_type == "application/json"


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter with injectable clock."""

    def __init__(
        self,
        limit: int = 120,
        window_seconds: float = 60.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit}")
        if window_seconds <= 0:
            raise ValueError(f"window_seconds must be > 0, got {window_seconds}")
        self._limit = limit
        self._window_seconds = window_seconds
        self._time_fn = time_fn
        self._events: dict[str, deque[float]] = {}

    def allow(self, client_key: str) -> bool:
        """Record a hit if under quota within the sliding window; otherwise reject."""
        now = self._time_fn()
        cutoff = now - self._window_seconds
        bucket = self._events.setdefault(client_key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self._limit:
            return False
        bucket.append(now)
        return True
