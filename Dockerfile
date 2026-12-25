# Multi-stage uv-based build.
# Default (last) target is the batch CLI image: `docker build -t fnd .`
# HTTP service target: `docker build --target serve -t fnd-api .`
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY fnd/ fnd/
RUN uv sync --frozen --no-dev

# Corpus stays in the builder stage; only the trained artifact crosses over.
RUN uv run python -m fnd.cli download && uv run python -m fnd.cli train


# HTTP service variant (explicit target, not the default).
FROM python:3.12-slim-bookworm AS serve

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FND_HOME=/app PATH="/app/.venv/bin:$PATH"
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY fnd/ fnd/
COPY --from=builder /app/artifacts/baseline.joblib artifacts/baseline.joblib

RUN useradd --create-home --uid 10001 fnd && chown -R fnd:fnd /app
USER fnd

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/readyz', timeout=2).status==200 else 1)"
ENTRYPOINT ["uvicorn", "fnd.api:app", "--host", "0.0.0.0", "--port", "8000"]


# Default target: the batch CLI image. Must stay last so a bare `docker build` picks it.
FROM python:3.12-slim-bookworm AS cli

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FND_HOME=/app PATH="/app/.venv/bin:$PATH"
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY fnd/ fnd/
COPY --from=builder /app/artifacts/baseline.joblib artifacts/baseline.joblib

RUN useradd --create-home --uid 10001 fnd && chown -R fnd:fnd /app
USER fnd

ENTRYPOINT ["python", "-m", "fnd.cli"]
CMD ["predict", "--text", "Paste an article here to classify it."]
