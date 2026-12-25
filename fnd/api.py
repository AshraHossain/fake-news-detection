"""Hardened FastAPI wrapper over the fake-news stylometry pipeline.

Run live: `uv run uvicorn fnd.api:app --reload`
Run offline mock: `FND_MOCK=1 uv run uvicorn fnd.api:app --reload`
"""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Awaitable, Callable
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse

from fnd import __version__
from fnd.adapters.mock_model import MockFakeNewsPipeline
from fnd.adapters.paths import default_model_path
from fnd.adapters.storage import load_pipeline
from fnd.contracts import (
    ArticleRequest,
    ExplanationResult,
    HealthStatus,
    ModelError,
    PredictionResult,
)
from fnd.core.classifier import explain_document, predict_documents
from fnd.core.security import (
    API_CSP,
    OWASP_BASE_HEADERS,
    UI_CSP,
    SlidingWindowRateLimiter,
    extract_presented_token,
    is_json_content_type,
    sanitize_request_id,
    verify_token,
)

_PUBLIC_PATHS = frozenset({"/", "/health", "/healthz", "/readyz", "/docs", "/openapi.json"})
_PROTECTED_POST_PATHS = frozenset({"/predict", "/explain"})


def _load_ui_html() -> str:
    """Load the self-contained web UI via `importlib.resources` (wheel-safe)."""
    return resources.files("fnd").joinpath("static/index.html").read_text(encoding="utf8")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _attach_security_headers(
    response: Response,
    request_id: str,
    elapsed_ms: float,
    is_html: bool,
) -> Response:
    for header, value in OWASP_BASE_HEADERS.items():
        response.headers[header] = value
    response.headers["Content-Security-Policy"] = UI_CSP if is_html else API_CSP
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


def create_app(
    *,
    mock_mode: bool | None = None,
    model_path: Path | None = None,
    auth_token: str | None = None,
    rate_limit_per_minute: int | None = None,
    max_payload_bytes: int | None = None,
    time_fn: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Create a configured, hardened FastAPI application instance."""
    resolved_mock = _env_bool("FND_MOCK", False) if mock_mode is None else mock_mode
    resolved_model_path = (
        Path(os.environ.get("FND_MODEL_PATH", str(default_model_path())))
        if model_path is None
        else Path(model_path)
    )
    resolved_token = (
        os.environ.get("API_AUTH_TOKEN", "").strip() if auth_token is None else auth_token.strip()
    )
    resolved_rate_limit = (
        _env_int("RATE_LIMIT_PER_MINUTE", 120)
        if rate_limit_per_minute is None
        else rate_limit_per_minute
    )
    resolved_max_bytes = (
        _env_int("MAX_PAYLOAD_BYTES", 262_144) if max_payload_bytes is None else max_payload_bytes
    )

    limiter = SlidingWindowRateLimiter(
        limit=max(1, resolved_rate_limit),
        window_seconds=60.0,
        time_fn=time_fn,
    )

    @lru_cache(maxsize=1)
    def get_pipeline() -> Any:
        if resolved_mock:
            return MockFakeNewsPipeline()
        return load_pipeline(resolved_model_path)

    application = FastAPI(title="Fake News Detection", version=__version__)

    @application.middleware("http")
    async def guardrails_middleware(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        request_id = sanitize_request_id(request.headers.get("X-Request-ID")) or str(uuid.uuid4())
        path = request.url.path
        is_html = path == "/"

        def finalize(resp: Response) -> Response:
            elapsed = (time.perf_counter() - started) * 1000.0
            return _attach_security_headers(resp, request_id, elapsed, is_html=is_html)

        # 1. Timing-safe authentication on non-probe API routes when configured
        if resolved_token and path not in _PUBLIC_PATHS:
            presented = extract_presented_token(
                request.headers.get("X-API-Key"),
                request.headers.get("Authorization"),
            )
            if not verify_token(presented, resolved_token):
                return finalize(JSONResponse(status_code=401, content={"detail": "unauthorized"}))

        # 2. Content-Type, payload size, and rate limits on POST endpoints
        if request.method == "POST" and path in _PROTECTED_POST_PATHS:
            if not is_json_content_type(request.headers.get("Content-Type")):
                return finalize(
                    JSONResponse(
                        status_code=415,
                        content={"detail": "Content-Type must be application/json"},
                    )
                )

            raw_length = request.headers.get("Content-Length")
            if (
                raw_length is not None
                and raw_length.isdigit()
                and int(raw_length) > resolved_max_bytes
            ):
                return finalize(
                    JSONResponse(
                        status_code=413,
                        content={"detail": f"payload exceeds {resolved_max_bytes} bytes"},
                    )
                )

            body = await request.body()
            if len(body) > resolved_max_bytes:
                return finalize(
                    JSONResponse(
                        status_code=413,
                        content={"detail": f"payload exceeds {resolved_max_bytes} bytes"},
                    )
                )

            client_host = request.client.host if request.client else "unknown"
            if not limiter.allow(client_host):
                return finalize(
                    JSONResponse(
                        status_code=429,
                        content={"detail": "rate limit exceeded"},
                        headers={"Retry-After": "60"},
                    )
                )

        response = await call_next(request)
        return finalize(response)

    def _require_pipeline() -> Any:
        try:
            return get_pipeline()
        except ModelError as exc:
            raise HTTPException(status_code=503, detail="model artifact unavailable") from exc

    def _probe_ready() -> HealthStatus:
        mode: Literal["live", "mock"] = "mock" if resolved_mock else "live"
        _require_pipeline()
        return HealthStatus(status="ok", mode=mode, model_loaded=True)

    @application.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _load_ui_html()

    @application.get("/healthz", response_model=HealthStatus)
    def healthz() -> HealthStatus:
        mode: Literal["live", "mock"] = "mock" if resolved_mock else "live"
        try:
            get_pipeline()
            return HealthStatus(status="ok", mode=mode, model_loaded=True)
        except ModelError:
            return HealthStatus(status="degraded", mode=mode, model_loaded=False)

    @application.get("/readyz", response_model=HealthStatus)
    def readyz() -> HealthStatus:
        return _probe_ready()

    @application.get("/health", response_model=HealthStatus)
    def health() -> HealthStatus:
        return _probe_ready()

    @application.post("/predict", response_model=PredictionResult)
    def predict(article: ArticleRequest) -> PredictionResult:
        pipeline = _require_pipeline()
        try:
            return predict_documents(pipeline, [article.text])[0]
        except ModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @application.post("/explain", response_model=ExplanationResult)
    def explain(article: ArticleRequest) -> ExplanationResult:
        pipeline = _require_pipeline()
        try:
            return explain_document(pipeline, article.text)
        except ModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return application


app: FastAPI = create_app()
