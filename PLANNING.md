# PLANNING.md — Fake News Detection (`fnd`)

Source of truth for project goals, scope, architecture, milestones, known gaps, and definition of done.

## Goals
1. **Honest, Calibrated Stylometry Classifier**: Provide a reproducible, probability-calibrated TF-IDF (word 1–2 + char 3–5) + `LinearSVC` baseline with word-level linear contribution explainability and transparent cross-domain failure reporting (`news.csv` vs. LIAR).
2. **Strict Layered Architecture**: Separate immutable contracts (`fnd/contracts.py`), pure deterministic core (`fnd/core/`), isolated I/O adapters (`fnd/adapters/`), and thin delivery surfaces (`fnd/api.py`, `fnd/cli.py`, `fnd/eval.py`), enforced by AST import-boundary tests.
3. **Defense-in-Depth Security**: Harden HTTP and download boundaries with timing-safe auth (`401`), sliding-window rate limiting (`429`), payload caps (`413`), JSON `Content-Type` enforcement (`415`), OWASP headers, XSS-safe DOM rendering, `<untrusted_context>` framing, and HTTPS allowlist SSRF checks.
4. **Offline-First Verification**: Guarantee 100% offline `pytest` execution (95%+ branch coverage) and a deterministic `python -m fnd.eval` scorecard wired into `make check` and CI.

## Non-Goals
- Claim verification or automated fact-checking against live knowledge bases.
- Automated content moderation or autonomous takedowns without human review.
- Replacing the stronger TF-IDF linear baseline with a heavier neural network as the default inference path.

## Layered System Architecture

```mermaid
flowchart LR
    subgraph Client["Client and CI Surface"]
        WEB["XSS-Safe Web UI"]
        CLI["fnd CLI"]
        EV["Offline Eval Harness"]
    end
    subgraph Edge["Edge and Guardrails"]
        MW["FastAPI Middleware (Auth 401, Rate 429, Size 413, MIME 415, OWASP, X-Request-ID)"]
        PROBES["Probes (/health, /healthz, /readyz)"]
    end
    subgraph Contracts["Frozen Contracts"]
        DTO["Pydantic Frozen DTOs (ArticleRequest, PredictionResult, ExplanationResult, EvalScorecard)"]
    end
    subgraph Core["Deterministic Pure Core"]
        VAL["Validation, Sanitization, untrusted_context Framing, HTTPS Guard"]
        CLF["TF-IDF + LinearSVC Pipeline, Explainability, Latency Percentiles"]
        SEC["Timing-Safe Auth and Sliding-Window Limiter"]
    end
    subgraph Adapters["Isolated I/O Adapters"]
        STORE["Atomic Joblib Storage"]
        DL["HTTPS Allowlisted Downloader"]
        DEEP["Optional GloVe + Conv1D + LSTM"]
        MOCK["MockFakeNewsPipeline (FND_MOCK=1)"]
    end
    subgraph Backends["Live Artifacts vs. Offline Mock"]
        ART[("Trained baseline.joblib + news.csv")]
        ZERO[("Zero-Artifact Deterministic Mock")]
    end

    WEB & CLI & EV --> MW
    MW --> PROBES
    MW --> SEC & DTO
    DTO --> VAL --> CLF
    CLF --> STORE & MOCK
    VAL --> DL
    STORE -. "Live Mode" .-> ART
    DL -. "HTTPS Download" .-> ART
    MOCK -. "Mock Mode (FND_MOCK=1)" .-> ZERO
    DEEP -. "Optional Extra" .-> ART
```

## End-to-End Request Sequence

```mermaid
sequenceDiagram
    autonumber
    actor Caller as Client / Web UI
    participant MW as FastAPI Guardrails Middleware
    participant Core as Core Validation & Classifier
    participant Adapter as Storage / Mock Adapter

    rect rgb(235, 244, 255)
        Note over Caller,MW: Edge Verification & Telemetry
        Caller->>MW: POST /explain {"text": "..."}
        MW->>MW: Assign X-Request-ID & start timer
        MW->>MW: Verify API_AUTH_TOKEN (timing-safe), Content-Type, Size Cap, Rate Limit
    end

    rect rgb(236, 250, 240)
        Note over MW,Adapter: Pure Core Classification & Explainability
        MW->>Core: Parse frozen ArticleRequest
        Core->>Adapter: get_pipeline() (cached baseline.joblib or MockFakeNewsPipeline)
        Adapter-->>Core: Probability-capable classifier
        Core->>Core: sanitize_text() & validate_documents() (20..200,000 chars)
        Core->>Core: predict_proba() + averaged LinearSVC word contributions
        Core-->>MW: Frozen ExplanationResult
    end

    MW-->>Caller: 200 OK + OWASP Headers + X-Request-ID + X-Process-Time-Ms
```

## Milestones
- **v0.1.0 (Complete)**: TF-IDF + calibrated `LinearSVC`, word-level explainability, initial FastAPI + UI, LIAR cross-domain benchmark, `MODEL_CARD.md`, and multi-stage Dockerfile.
- **v0.2.0 (Complete)**: Layered architecture (`contracts`, `core`, `adapters`), `uv` packaging, OWASP API hardening, XSS-safe UI, offline `MockFakeNewsPipeline`, CLI flag fix, `fnd.eval` scorecard, 99%+ branch coverage, and enterprise governance docs.
- **v0.2.1 (Complete)**: Normalized Antigravity/Claude/Codex harness paths (zero symlinked skill dirs), sanitized `X-Request-ID` and `503` error boundaries, bounded rate-limiter client map, container `cap_drop: [ALL]` + pinned image tags, `100.00%` branch coverage with adapter/harness AST invariants.
- **v0.2.2 (Complete)**: Hardened rate limiter to fail closed at `max_clients`, added redirect-validated HTTPS downloads with streaming byte caps, 3-attempt retry kill switch, and guaranteed `.partial` cleanup across all downloaders (`fetch_https_bytes` + `atomic_write_bytes`), expanded offline eval guardrails to `11/11`, raised coverage gate to `>= 90%`, wired `pip-audit` into `Makefile`/CI, and ignored local harness state dirs.
- **v0.3.0 (Current)**: Shippable package release — wheel-safe `FND_HOME` / XDG data paths (`fnd/adapters/paths.py`), PEP 561 `fnd/py.typed`, `importlib.resources` web UI loading, lazy `[eval]` optional extra + `fnd --version`, clean sdist allowlist + PyPI metadata, isolated wheel CI smoke test (`make smoke-wheel`), and OIDC Trusted Publishing `release.yml`.

## Known Gaps & Limits
- In-domain accuracy (`0.9492` on 2016 US-election `news.csv`) drops to `0.4738` on short political claims (LIAR) due to domain/publisher style shift; see [MODEL_CARD.md](MODEL_CARD.md).
- Rate limiting is per-process in-memory (`SlidingWindowRateLimiter`); horizontally scaled deployments should place a shared gateway/Redis limiter in front of the service.
- `fnd/adapters/deep_keras.py` requires the optional `deep` extra (`tensorflow`) and is verified offline via unit mocks in default CI.

## Definition of Done
- `make check` (`ruff check`, `ruff format --check`, `mypy fnd scripts`, `pytest --cov=fnd`, `python -m fnd.eval`) exits `0` with zero warnings and `>= 90%` branch coverage (target `>= 95%`).
- Every documented command in [README.md](README.md) and [AGENTS.md](AGENTS.md) is verified against live command output.
- [SECURITY.md](SECURITY.md), [ARCHITECTURE.md](ARCHITECTURE.md), [MODEL_CARD.md](MODEL_CARD.md), and [graphify-out/GRAPH_REPORT.md](graphify-out/GRAPH_REPORT.md) are synchronized with the codebase.
