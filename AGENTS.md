# AGENTS.md — Fake News Detection (`fnd`)

Portable instructions for **Antigravity (Gemini)**, **Claude Code**, and other coding agents.

## What This Project Is
A calibrated TF-IDF (word 1–2 + char 3–5) + `LinearSVC` news stylometry classifier (`fnd/`) with linear word-contribution explainability, an OWASP-hardened FastAPI service + XSS-safe web UI, an optional GloVe+Conv1D+LSTM reference model, and a reproducible offline evaluation harness.

## Verified Commands
```bash
make setup                                              # uv sync --group dev
make check                                              # ruff lint/format + mypy + pytest (branch cov >=80%) + eval
make lint                                               # uv run ruff check . && uv run ruff format --check .
make typecheck                                          # uv run mypy fnd scripts
make test                                               # uv run pytest --cov=fnd --cov-report=term-missing --cov-fail-under=80
make eval                                               # uv run python -m fnd.eval
make dev-mock                                           # FND_MOCK=1 uv run uvicorn fnd.api:app --reload
uv run python -m fnd.cli predict --mock --text "..."    # offline mock CLI classification
uv run python -m fnd.cli explain --mock --text "..."    # offline mock CLI word-driver explanation
```

## Module Layout
```text
fnd/
  contracts.py          # Frozen Pydantic DTOs (ArticleRequest, PredictionResult, ExplanationResult, EvalReport, HealthStatus, EvalScorecard) + domain errors
  core/                 # Pure deterministic Python: validation, <untrusted_context> framing, TF-IDF+LinearSVC pipeline, explainability, timing-safe security helpers
  adapters/             # Isolated I/O: joblib storage, HTTPS corpus downloader, offline MockFakeNewsPipeline, optional TensorFlow/GloVe adapter
  data.py & model.py    # Backward-compatible public facades over core/ and adapters/
  deep.py               # Backward-compatible facade over adapters/deep_keras.py
  api.py                # Thin FastAPI app + OWASP/telemetry/auth/rate-limit middleware + /health, /healthz, /readyz, /predict, /explain, /
  static/index.html     # Self-contained XSS-safe web UI (DOM textContent rendering)
  cli.py & eval.py      # Offline-capable CLI (`fnd`) & deterministic eval/guardrail scorecard runner
scripts/
  crossdomain_eval.py   # LIAR dataset cross-domain honesty benchmark
```

## Governance & Repo-Specific Invariants
- **Planning & Architecture**: Keep [PLANNING.md](PLANNING.md), [ARCHITECTURE.md](ARCHITECTURE.md), [MODEL_CARD.md](MODEL_CARD.md), and [SECURITY.md](SECURITY.md) aligned with code changes; refresh `graphify-out/` after structural edits.
- **Strict Layering**: `fnd/contracts.py` and `fnd/core/` never import `fastapi`, `uvicorn`, `urllib`, `joblib`, `tensorflow`, or read `os.environ` (enforced by AST tests in `tests/test_invariants.py`).
- **Immutability**: All DTOs and schemas use `ConfigDict(frozen=True)` or `@dataclass(frozen=True)` with immutable collections (`tuple`, `frozenset`).
- **Honest Stylometry Framing**: Never claim fact-checking or truth verification; preserve cross-domain LIAR limits in docs and UI.
- **Defense-in-Depth & Offline-First**: Timing-safe `API_AUTH_TOKEN` (`401`), sliding-window rate limit (`429`), size cap (`413`), JSON MIME enforcement (`415`), HTTPS allowlist for downloads, `<untrusted_context>` framing, and offline-by-default `pytest` (`branch = true`).
