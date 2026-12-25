# AGENTS.md — Fake News Detection (`fnd`)

> Canonical agent instructions for **Antigravity (`agy`)**, **Gemini**, **Claude Code**, and **Codex** (`GEMINI.md` and `CLAUDE.md` symlink here). Inherits global rules from `~/.agents/AGENTS.md` and `~/.agents/PARTNERSHIP_PROTOCOL.md`.

## Source of Truth & Scoped Customizations
- **Plan & Architecture**: [PLANNING.md](PLANNING.md), [ARCHITECTURE.md](ARCHITECTURE.md), [MODEL_CARD.md](MODEL_CARD.md), [SECURITY.md](SECURITY.md)
- **Scoped Rules**: `.agents/rules/*.md` (per-file symlinks in `.claude/rules/`)
- **Repo Skills**: `.agents/skills/*/SKILL.md` (per-file symlinks in `.claude/skills/*/SKILL.md`; never symlink skill directories)

## What This Project Is
A calibrated TF-IDF (word 1–2 + char 3–5) + `LinearSVC` news stylometry classifier (`fnd/`) with linear word-contribution explainability, an OWASP-hardened FastAPI service + XSS-safe web UI, an optional GloVe+Conv1D+LSTM reference model, and a reproducible offline evaluation harness.

## Verified Commands
```bash
make setup                                              # uv sync --group dev
make check                                              # ruff lint/format + mypy + pytest (branch cov >=90%) + eval
make lint                                               # uv run ruff check . && uv run ruff format --check .
make typecheck                                          # uv run mypy fnd scripts
make test                                               # uv run pytest --cov=fnd --cov-report=term-missing --cov-fail-under=90
make eval                                               # uv run python -m fnd.eval
make audit                                              # online pip-audit against uv.lock dependencies
make smoke-wheel                                        # build clean wheel/sdist & verify isolated wheel install
make dev-mock                                           # FND_MOCK=1 uv run uvicorn fnd.api:app --reload
uv run python -m fnd.cli predict --mock --text "..."    # offline mock CLI classification
uv run python -m fnd.cli explain --mock --text "..."    # offline mock CLI word-driver explanation
```

## Module Layout
```text
fnd/
  contracts.py          # Frozen Pydantic DTOs (ArticleRequest, PredictionResult, ExplanationResult, EvalReport, HealthStatus, EvalScorecard) + domain errors
  core/                 # Pure deterministic Python: validation, <untrusted_context> framing, TF-IDF+LinearSVC pipeline, explainability, timing-safe security helpers
  adapters/             # Isolated I/O: wheel-safe paths (FND_HOME/XDG), joblib storage, HTTPS downloader, offline mock, optional TensorFlow/GloVe
  py.typed              # PEP 561 typing marker for downstream consumers
  data.py & model.py    # Backward-compatible public facades over core/ and adapters/
  deep.py               # Backward-compatible facade over adapters/deep_keras.py
  api.py                # Thin FastAPI app + OWASP/telemetry/auth/rate-limit middleware + /health, /healthz, /readyz, /predict, /explain, /
  static/index.html     # Self-contained XSS-safe web UI (DOM textContent rendering)
  cli.py & eval.py      # Offline-capable CLI (`fnd`) & deterministic eval/guardrail scorecard runner
scripts/
  crossdomain_eval.py   # LIAR dataset cross-domain honesty benchmark
```

## Inherited Standards (Global + Repo)
- **Strict Layering & Immutability**: `fnd/contracts.py` and `fnd/core/` never import `fastapi`, `starlette`, `uvicorn`, `urllib.request`, `joblib`, `tensorflow`, `httpx*`, or read `os.environ` (AST-enforced in `tests/test_invariants.py`). All DTOs use `ConfigDict(frozen=True)` or `@dataclass(frozen=True)` with `tuple`/`frozenset`.
- **Honest Stylometry Framing**: Never claim fact-checking or truth verification; preserve cross-domain LIAR limits in docs and UI.
- **TDD & Offline Verification**: Write failing tests first (red-green-refactor), mark every test `@pytest.mark.{unit,integration,live}`, keep default `pytest` 100% offline (`-m 'not live'`) with `>= 90%` branch coverage (target `>= 95%`), and run `make check` before claiming done.
- **Security & Defense-in-Depth**: Timing-safe `API_AUTH_TOKEN` (`401`), fail-closed bounded sliding-window rate limit (`429`), payload byte cap (`413`), JSON MIME enforcement (`415`), OWASP headers, XSS-safe DOM UI (zero `.innerHTML`), redirect-validated HTTPS allowlist downloads with byte caps and 3-attempt retry kill switch (`fetch_https_bytes`), atomic `.partial` cleanup (`atomic_write_bytes`), and `<untrusted_context>` framing.
- **Containers & CI**: Pin base image tags/digests (never `:latest`), multi-stage builds, non-root `USER` (`fnd`, UID `10001`), `.dockerignore`, `HEALTHCHECK`, read-only rootfs + `cap_drop: [ALL]` in Compose, and exact `make check` parity in `.github/workflows/ci.yml`.
- **Cloud / Vertex AI / ADK Extensions (If Added)**: Keep deterministic logic in `fnd/core/`; isolate any `google-genai` / Vertex AI / ADK adapters in `fnd/adapters/` using `uv` + ADC auth (never hardcoded keys), frozen contracts, bounded retries/timeouts/fallbacks, and offline mocks.
- **Token Efficiency & Harness Hygiene**: Prefer minimal standard-library/existing patterns (Ponytail), keep rule files concise (`<100` lines, `<12,000` chars), refresh `graphify-out/` after structural edits, and use Conventional Commits (`type(scope): description`).
