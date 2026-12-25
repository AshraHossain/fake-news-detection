# Fake News Detection (`fnd`)

[![CI](https://github.com/AshraHossain/fake-news-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/AshraHossain/fake-news-detection/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Coverage 100%](https://img.shields.io/badge/coverage-100%25-2ea44f)
![Ruff](https://img.shields.io/badge/lint-ruff-261230?logo=ruff)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

A calibrated TF-IDF (word 1–2 + char 3–5) + `LinearSVC` news stylometry classifier with word-level linear explainability, an OWASP-hardened FastAPI service + XSS-safe web UI, and a deterministic offline evaluation harness. Designed for honest ML engineering: strong in-domain calibration paired with explicit cross-domain failure reporting.

---

## Results & Honest Cross-Domain Benchmark

### 1. Corpus Benchmark (`news.csv` Held-Out 20%, Stratified, Seed 42)

| Model | Accuracy | F1 (FAKE) | ROC-AUC | Train Time |
|---|---|---|---|---|
| TF-IDF (word 1–2 + char 3–5) -> calibrated `LinearSVC` | **0.9492** | **0.9493** | **0.9895** | ~55 s CPU |
| GloVe-50d -> Conv1D -> LSTM (`fnd/adapters/deep_keras.py`) | ~0.75 val | — | — | minutes + 820 MB download |

5-fold CV on the training split: macro-F1 `0.9572 +/- 0.0062`.

### 2. The 95% Is Domain-Bound (Cross-Domain LIAR Collapse)

On the **LIAR** dataset (1,279 short political claims — a completely different distribution), the same model drops to **0.4738**, below chance:

| Benchmark | In-Domain (`news.csv`) | Cross-Domain (LIAR) |
|---|---|---|
| Accuracy | 0.9492 | **0.4738** (`-0.4754` drop) |

That collapse is the honest headline: the classifier learned article and publisher *style*, not factual truthfulness. Reproduce locally with `uv run python scripts/crossdomain_eval.py`. Full intended-use limits are documented in [MODEL_CARD.md](MODEL_CARD.md).

### 3. Reproducible Offline Evaluation & Guardrail Scorecard (`make eval`)

Executed offline with zero network calls or external artifacts (`uv run python -m fnd.eval`):

| Metric | Measured Result |
|---|---|
| Synthetic Benchmark Samples | `40` held-out articles (stratified 25% split) |
| Accuracy / F1 (FAKE) / ROC-AUC | `1.0000` / `1.0000` / `1.0000` |
| Security Guardrail Pass Rate (`401`, `415`, `413`, `422`, `200`+OWASP, `429`, `<untrusted_context>`, SSRF URL, `X-Request-ID`, sanitized `503`, SSRF redirect) | **11 / 11 (100.0%)** |
| Inference Latency (p50 / p95) | `1.28 ms` / `1.32 ms` |

---

## Architecture

### Layered System Architecture

```mermaid
flowchart LR
    subgraph Client["Client and CI Surface"]
        WEB["XSS-Safe Web UI (index.html)"]
        CLI["fnd CLI (fnd/cli.py)"]
        EV["Eval Harness (fnd/eval.py)"]
    end
    subgraph Edge["Edge and Guardrails (fnd/api.py)"]
        MW["Telemetry & Security Middleware (401/413/415/429, OWASP, X-Request-ID)"]
        PROBES["Health Probes (/health, /healthz, /readyz)"]
    end
    subgraph Core["Deterministic Pure Core (fnd/core/ & fnd/contracts.py)"]
        DTO["Frozen Pydantic Contracts"]
        VAL["Sanitizer, untrusted_context Framing, HTTPS Guard"]
        CLF["TF-IDF + Calibrated LinearSVC & Word Explainer"]
        SEC["Timing-Safe Token Check & Sliding-Window Limiter"]
    end
    subgraph Adapters["Isolated I/O Adapters (fnd/adapters/)"]
        STORE["Atomic Joblib Storage"]
        DL["HTTPS Allowlisted Downloader"]
        MOCK["MockFakeNewsPipeline (FND_MOCK=1)"]
        DEEP["Optional GloVe + Conv1D + LSTM"]
    end
    subgraph Backends["Live Artifacts vs. Offline Mock"]
        LIVE[("baseline.joblib + news.csv")]
        OFFLINE[("Zero-Artifact Offline Mock")]
    end

    WEB & CLI & EV --> MW
    MW --> PROBES & SEC & DTO
    DTO --> VAL --> CLF
    CLF --> STORE & MOCK
    VAL --> DL
    STORE -. "Live Mode" .-> LIVE
    DL -. "HTTPS Download" .-> LIVE
    MOCK -. "Mock Mode (FND_MOCK=1)" .-> OFFLINE
    DEEP -. "Optional --extra deep" .-> LIVE
```

### End-to-End Request Choreography

```mermaid
sequenceDiagram
    autonumber
    actor Caller as Client / Web UI
    participant MW as FastAPI Guardrails Middleware
    participant Core as Pure Core (validation + classifier)
    participant Adp as Storage / Mock Adapter

    rect rgb(235, 244, 255)
        Note over Caller,MW: Edge Telemetry & OWASP Enforcement
        Caller->>MW: POST /explain {"text": "..."}
        MW->>MW: Assign X-Request-ID & start latency clock
        MW->>MW: Verify API_AUTH_TOKEN (401), JSON MIME (415), Size Cap (413), Rate Limit (429)
    end

    rect rgb(236, 250, 240)
        Note over MW,Adp: Deterministic Classification & Word Attribution
        MW->>Core: Parse frozen ArticleRequest
        Core->>Adp: Load cached baseline.joblib (live) or MockFakeNewsPipeline (mock)
        Adp-->>Core: Probability-capable classifier
        Core->>Core: sanitize_text() & validate_documents() (20..200,000 chars)
        Core->>Core: predict_proba() + averaged LinearSVC word weights
        Core-->>MW: Frozen ExplanationResult
    end

    MW-->>Caller: 200 OK + OWASP Headers + X-Request-ID + X-Process-Time-Ms
```

---

## Quickstart

### 1. One-Command Setup, Build & Verification

```bash
make setup        # uv sync --group dev
make check        # ruff lint/format + mypy strict + pytest (>=90% branch cov) + offline eval scorecard
make audit        # online pip-audit vulnerability check against uv.lock
make smoke-wheel  # build wheel & clean sdist, then smoke-test in an isolated environment
```

Installable as a standard Python package (override default data/artifact directory with `FND_HOME`; wheel installs default to `$XDG_DATA_HOME/fnd` or `~/.local/share/fnd`):

```bash
pip install fake-news-detection            # CLI (`fnd --version`) + FastAPI server + library
pip install 'fake-news-detection[eval]'    # adds TestClient/httpx2 for `fnd eval`
pip install 'fake-news-detection[deep]'    # adds optional TensorFlow/GloVe model
```

### 2. Offline Mock Mode (Zero Artifacts Required)

```bash
uv run python -m fnd.cli predict --mock --text "SHOCKING: secret documents prove everything you know is a lie."
uv run python -m fnd.cli explain --mock --text "The committee said Monday officials reported quarterly figures."
make dev-mock  # FND_MOCK=1 uv run uvicorn fnd.api:app --reload
```

### 3. Full Corpus Training, Evaluation & Live Serving

```bash
uv run python -m fnd.cli download
uv run python -m fnd.cli train --cross-validate
uv run python -m fnd.cli evaluate --data data/news.csv
uv run python -m fnd.cli predict --text "SHOCKING: secret documents prove everything you know is a lie."
uv run python -m fnd.cli explain --text "SHOCKING: the rigged election the media refuses to report."
make dev       # http://localhost:8000/ (Web UI), /docs, /healthz, /readyz, /predict, /explain
```

```bash
curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text":"The committee said Wednesday it would raise rates a quarter point."}'
```

Optional deep-learning reference model (`tensorflow`):

```bash
uv sync --extra deep
uv run python -m fnd.cli deep-train
```

### 4. Docker & Docker Compose

```bash
# Default target: batch CLI image (trains baseline during build)
make docker-build
docker run --rm fnd:0.3.0 predict --text "SHOCKING: secret documents prove everything you know is a lie."

# HTTP API target (non-root UID 10001 + /readyz healthcheck)
make docker-build-api
docker run --rm -p 8000:8000 fnd-api:0.3.0

# Or via Docker Compose
docker compose up --build
```

---

## Security Controls & Operational Guardrails

Full threat model in [SECURITY.md](SECURITY.md):

- **Timing-Safe Auth (`401`)**: Optional `API_AUTH_TOKEN` verified with `hmac.compare_digest` via `X-API-Key` or `Authorization: Bearer <token>`; probes (`/health`, `/healthz`, `/readyz`) remain unauthenticated.
- **Abuse & Boundary Controls**: Fail-closed bounded sliding-window rate limiting (`RATE_LIMIT_PER_MINUTE`, `max_clients=10_000`, `429` + `Retry-After: 60`), byte cap (`MAX_PAYLOAD_BYTES`, `413`), strict JSON `Content-Type` (`415`), and minimum/maximum document length validation (`422`).
- **OWASP Headers & XSS-Safe UI**: Sanitized `X-Request-ID`, `X-Process-Time-Ms`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, strict `Content-Security-Policy`, sanitized `503` errors, and zero `.innerHTML` in `fnd/static/index.html`.
- **SSRF, Download & Prompt-Injection Hygiene**: Outbound downloads use `fetch_https_bytes()` (`https://` + host allowlists on initial and redirected hops, streaming byte caps, 3-attempt bounded retries) and `atomic_write_bytes()` (`.partial` cleanup on failure); untrusted text can be safely framed with `frame_untrusted_text()` (`<untrusted_context>`).

---

## Project Layout

| Path | Role |
|---|---|
| `fnd/contracts.py` | Frozen Pydantic DTOs & domain errors (`DataError`, `ModelError`) |
| `fnd/core/` | Pure deterministic validation, `<untrusted_context>` framing, TF-IDF+SVM classifier, security primitives |
| `fnd/adapters/` | Isolated joblib storage, HTTPS downloader, offline `MockFakeNewsPipeline`, optional Keras/GloVe adapter |
| `fnd/api.py` & `fnd/static/index.html` | Hardened FastAPI service (`/`, `/health`, `/healthz`, `/readyz`, `/predict`, `/explain`) + XSS-safe Web UI |
| `fnd/cli.py` & `fnd/eval.py` | `fnd` CLI and deterministic offline evaluation & guardrail scorecard runner |
| `fnd/{data,model,deep}.py` | Backward-compatible public facades |
| `scripts/crossdomain_eval.py` | LIAR cross-domain honesty benchmark |
| `PLANNING.md` / `ARCHITECTURE.md` / `MODEL_CARD.md` / `SECURITY.md` | Governance, design decisions, honest limits, and threat model |

## Known Limits

- **Domain-bound stylometry**: Trained on 2016 US-election English news articles. Part of the 95% accuracy reflects publisher/outlet style rather than falsehood; expect sharp accuracy drops on other domains, eras, or languages.
- **Not a fact-checker**: Cannot judge whether a well-written claim is factually true. Do not use for automated moderation without human review.
- **Retrain & re-measure** before applying to any new corpus; never carry `0.9492` onto new distributions.

## Provenance & License

Optional deep-learning hyperparameters (GloVe 50d, `maxlen=54`, Conv1D-64/kernel-5, MaxPool-4, LSTM-64) follow the [GeeksforGeeks TensorFlow walkthrough](https://www.geeksforgeeks.org/nlp/fake-news-detection-model-using-tensorflow-in-python/); all source code is written fresh. Corpus mirrored from [lutzhamel/fake-news](https://github.com/lutzhamel/fake-news). Released under the [MIT License](LICENSE).
