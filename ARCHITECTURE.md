# Architecture — Fake News Detection (`fnd`)

`fake-news-detection` is structured as a strict four-layer Python package so deterministic ML, text validation, and security logic remain completely decoupled from HTTP transport, CLI parsing, and disk/network I/O.

## Layer Responsibilities & Dependency Direction

| Layer | Modules | Allowed Dependencies | Forbidden Imports (AST-Enforced) |
|---|---|---|---|
| **Contracts** | `fnd/contracts.py` | stdlib, `pydantic`, `numpy` | `fastapi`, `starlette`, `uvicorn`, `urllib.request`, `joblib`, `tensorflow`, `os.environ` |
| **Pure Core** | `fnd/core/{validation,classifier,security}.py` | stdlib, `contracts`, `numpy`, `pandas`, `scikit-learn` | `fastapi`, `starlette`, `uvicorn`, `urllib.request`, `joblib`, `tensorflow`, `os.environ` |
| **Adapters** | `fnd/adapters/{paths,storage,downloader,mock_model,deep_keras}.py` | `contracts`, `core`, `joblib`, `urllib.request`, optional `tensorflow` | `fastapi`, `uvicorn` |
| **Delivery & Eval** | `fnd/{api,cli,eval}.py`, `fnd/{data,model,deep}.py` | All internal layers + `fastapi`/`uvicorn` (API only) | N/A |

Boundary rules are enforced automatically on every test run in `tests/test_invariants.py`.

## Layered System Architecture

```mermaid
flowchart LR
    subgraph Client["Client and CI Surface"]
        WEB["XSS-Safe Web UI (index.html)"]
        CLI["fnd CLI (fnd/cli.py)"]
        EV["Eval Harness (fnd/eval.py)"]
    end
    subgraph Edge["Edge and Guardrails (fnd/api.py)"]
        MW["Middleware (X-Request-ID, Latency, OWASP, Auth 401, Rate 429, Size 413, MIME 415)"]
        PROBES["Probes (/health, /healthz, /readyz)"]
    end
    subgraph Core["Deterministic Pure Core (fnd/core/)"]
        VAL["validation.py (Sanitizer, untrusted_context, HTTPS Guard, Split)"]
        CLF["classifier.py (TF-IDF + Calibrated LinearSVC, Explain, Percentiles)"]
        SEC["security.py (Timing-Safe Token Check, SlidingWindowRateLimiter)"]
    end
    subgraph Adapters["Isolated Service Adapters (fnd/adapters/)"]
        STORE["storage.py (Atomic Joblib)"]
        DL["downloader.py (HTTPS Allowlist)"]
        MOCK["mock_model.py (FND_MOCK=1)"]
        DEEP["deep_keras.py (Optional TensorFlow)"]
    end
    subgraph Backends["Live Artifacts vs. Offline Mock"]
        DISK[("artifacts/baseline.joblib + data/news.csv")]
        MEM[("Zero-Artifact Deterministic Lexicon")]
    end

    WEB & CLI & EV --> MW
    MW --> PROBES & SEC
    MW --> VAL --> CLF
    CLF --> STORE & MOCK
    VAL --> DL
    STORE -. "Live Mode" .-> DISK
    DL -. "HTTPS Download" .-> DISK
    MOCK -. "Offline Mock Mode" .-> MEM
    DEEP -. "Optional --extra deep" .-> DISK
```

## Runtime Request Choreography

```mermaid
sequenceDiagram
    autonumber
    actor User as Client / Browser
    participant API as FastAPI Middleware & Router
    participant Sec as core/security.py
    participant Val as core/validation.py
    participant Clf as core/classifier.py
    participant Adp as adapters/{storage,mock_model}

    rect rgb(235, 244, 255)
        Note over User,Sec: Edge Guardrails
        User->>API: POST /predict or /explain
        API->>Sec: verify_token() + is_json_content_type() + limiter.allow()
        Sec-->>API: Allowed (or short-circuit 401/415/413/429)
    end

    rect rgb(236, 250, 240)
        Note over API,Adp: Deterministic Classification & Explanation
        API->>Val: ArticleRequest -> sanitize_text() & validate_documents()
        API->>Adp: Load cached baseline.joblib or MockFakeNewsPipeline
        Adp-->>Clf: Fitted classifier
        Clf->>Clf: predict_proba() + mean_svm_coefficients() word dot-products
        Clf-->>API: Frozen PredictionResult / ExplanationResult
    end

    API-->>User: 200 JSON + OWASP Headers + X-Request-ID + X-Process-Time-Ms
```

## Key Design Decisions

1. **Word + Character TF-IDF + Calibrated `LinearSVC` over GloVe-50d LSTM**: On `news.csv`, the linear baseline reaches `0.9492` held-out accuracy (`0.9895` ROC-AUC) in ~55 s CPU vs. ~0.75 validation accuracy for truncated 54-token GloVe-50d Conv1D-LSTM. Character `3–5` n-grams resist spacing/obfuscation tricks while `CalibratedClassifierCV(cv=5, method="sigmoid")` yields calibrated probabilities.
2. **Exact Linear Fold-Averaged Explainability**: `mean_svm_coefficients()` averages the 5 per-fold `LinearSVC` weight vectors and orients them so positive weights always push toward `FAKE`. Only word n-grams (`word__*`) are surfaced in `ExplanationResult` so drivers stay human-readable.
3. **Backward-Compatible Facades**: `fnd/data.py`, `fnd/model.py`, and `fnd/deep.py` re-export the layered core/adapter APIs so existing import paths stay intact while all new code targets frozen contracts.
4. **Offline Mock Adapter (`FND_MOCK=1`)**: `MockFakeNewsPipeline` implements the same `ClassifierProtocol` + `explain_terms()` interface, enabling sub-millisecond demos, API integration tests, and CI verification without committing binary `.joblib` models or downloading 30 MB CSVs.
