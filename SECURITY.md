# Security Policy & Threat Model

## Threat Model & Mitigations

| Threat Vector | Risk | Mitigation Implemented |
|---|---|---|
| **Unauthorized API Access (`401`)** | Unauthenticated callers invoking `/predict` or `/explain` in protected deployments. | Timing-safe token verification (`hmac.compare_digest`) in `fnd/core/security.py` via `X-API-Key` or `Authorization: Bearer <token>` whenever `API_AUTH_TOKEN` is set; container probes (`/health`, `/healthz`, `/readyz`) stay unauthenticated. |
| **Abuse / CPU Exhaustion (`429`)** | Burst traffic saturating TF-IDF vectorization and SVM scoring. | Per-client `SlidingWindowRateLimiter` (`RATE_LIMIT_PER_MINUTE`, default `120` req/min) with expired-bucket pruning and a fail-closed `max_clients` cap (`10,000`) preventing unbounded memory growth under unique-IP floods; returns `HTTP 429 Too Many Requests` with `Retry-After: 60`. |
| **Unbounded Payload / Memory DoS (`413`)** | Oversized JSON bodies exhausting server memory. | Middleware enforces `MAX_PAYLOAD_BYTES` (default `262,144` bytes / 256 KB) on both `Content-Length` and actual body length (`HTTP 413`), paired with Pydantic `ArticleRequest(max_length=200_000)` and `validate_documents()` bounds. |
| **Unsupported Content-Type (`415`)** | Non-JSON payloads submitted to inference endpoints. | Middleware requires `application/json` on `POST /predict` and `POST /explain` (`HTTP 415 Unsupported Media Type`). |
| **DOM Cross-Site Scripting (XSS)** | Model vocabulary terms or echoed inputs executing scripts in the web UI. | `fnd/static/index.html` renders all verdict labels and explanation chips exclusively via `document.createElement()` and `textContent` (zero `.innerHTML`, enforced by `tests/test_invariants.py`), reinforced by strict `Content-Security-Policy` headers. |
| **Indirect Prompt / Log Injection** | Untrusted article bodies containing control characters or XML breakout tags if forwarded to downstream LLM or logging pipelines. | `sanitize_text()` strips NUL/control bytes, `frame_untrusted_text()` neutralizes `<untrusted_context>` / `</untrusted_context>` breakout tags, and `sanitize_request_id()` rejects malformed `X-Request-ID` headers before reflection. |
| **SSRF & Arbitrary File Read on Download** | Malicious `url` or HTTP `302` redirect passed to corpus/GloVe/LIAR downloaders targeting `file://`, `http://`, or cloud metadata (`169.254.169.254`). | `fetch_https_bytes()` validates both the initial URL and every HTTP redirect hop (`_SafeHTTPSRedirectHandler`) via `validate_https_url()` (HTTPS only, private/loopback/link-local IPs and `localhost` blocked, explicit host allowlists), enforces streaming byte caps, and bounds transient retries to 3 attempts. |
| **Partial / Corrupted Artifacts** | Crash mid-write leaving truncated CSVs or `.joblib` models on disk. | `save_pipeline()` and `atomic_write_bytes()` (used by `download_corpus()`, `ensure_glove()`, and `load_liar()`) write to `.partial` temporary files, unlink them on any failure, and atomically swap via `Path.replace()`. |
| **OWASP HTTP Response Hardening & Error Hygiene** | MIME sniffing, clickjacking, caching of sensitive responses, or internal path disclosure on missing artifacts. | Middleware attaches `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, `Content-Security-Policy`, validated `X-Request-ID`, and `X-Process-Time-Ms`; missing model artifacts return sanitized `HTTP 503` without local filesystem paths. |
| **Static Security Linting, Dependency Audit & Container Hardening** | Insecure Python patterns, vulnerable dependencies, or running containers as `root`. | Ruff flake8-bandit (`S`) rules run in `make check` and CI, `make audit` (`pip-audit`) checks pinned `uv.lock` dependencies in CI, multi-stage `Dockerfile` runs as unprivileged user `fnd` (`UID 10001`), and `docker-compose.yml` enables `read_only`, `cap_drop: [ALL]`, and `no-new-privileges:true`. |

## Model Persistence Caveat

`scikit-learn` pipelines are persisted with `joblib` (pickle-based). Only load `.joblib` artifacts produced by your own trusted training pipeline — never deserialize untrusted third-party `.joblib` files.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories rather than opening a public issue.
