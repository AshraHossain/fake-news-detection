# Changelog

All notable changes to `fake-news-detection` are documented in this file.

## [0.3.0] - 2026-12-25

### Added
- Wheel-safe default path resolution (`fnd/adapters/paths.py`): respects `FND_HOME`, editable source/container roots, and `$XDG_DATA_HOME/fnd` (`~/.local/share/fnd`) so non-editable wheel installs never write into `site-packages/`.
- PEP 561 `fnd/py.typed` typing marker, `fnd --version` CLI flag, `[eval]` optional extra (`httpx2`) with lazy import and actionable error when absent, and `importlib.resources` web UI loading in `fnd/api.py`.
- Shippable packaging metadata in `pyproject.toml` (`[project.urls]`, `keywords`, `classifiers`, PEP 639 `license`/`license-files`, and explicit `[tool.hatch.build.targets.sdist]` allowlist excluding internal agent/graph files and symlinks).
- Isolated wheel build & runtime smoke test (`make smoke-wheel` and CI `package` job) plus tag/OIDC `.github/workflows/release.yml` (GitHub Release artifacts on `v*` tags; opt-in PyPI Trusted Publishing via `workflow_dispatch`).

## [0.2.2] - 2026-12-25

### Changed
- Hardened `SlidingWindowRateLimiter` in `fnd/core/security.py` to fail closed when `max_clients` active buckets are full after pruning, preventing unbounded memory growth under unique-IP floods.
- Added shared `fetch_https_bytes()` and `atomic_write_bytes()` helpers in `fnd/adapters/downloader.py` (reused by `download_corpus()`, `ensure_glove()`, and `scripts/crossdomain_eval.py`) enforcing SSRF redirect-hop re-validation (`_SafeHTTPSRedirectHandler`), streaming max download byte caps, bounded 3-attempt retries with exponential backoff, and guaranteed `.partial` cleanup on failure.
- Expanded `fnd.eval` offline guardrail scorecard from `8` to `11` checks (adding malformed `X-Request-ID` rejection, sanitized `503` missing-artifact responses, and SSRF redirect blocking).
- Raised the enforced branch coverage floor from `80%` to `90%` (`pyproject.toml`, `Makefile`), added `make audit` (`pip-audit` against `uv.lock`) to `.github/workflows/ci.yml`, ignored local harness state (`.claude-flow/`, `.serena/`, `.swarm/`) in `.gitignore` and `.dockerignore`, and refreshed docs and `graphify-out/`.

## [0.2.1] - 2026-12-13

### Changed
- Standardized Antigravity / Claude / Codex harness instructions: consolidated unique rules into `AGENTS.md`, symlinked `GEMINI.md` and `CLAUDE.md` to `AGENTS.md`, and replaced symlinked `.agents/rules` and `.agents/skills` directories with real canonical directories and per-file relative symlinks in `.claude/`.
- Hardened FastAPI error & telemetry boundaries: validated `X-Request-ID` headers (`sanitize_request_id()`), returned sanitized `HTTP 503` without local filesystem path disclosure when model artifacts are missing on `/readyz`, `/health`, `/predict`, and `/explain`, and added expired-bucket pruning (`max_clients=10_000`) to `SlidingWindowRateLimiter`.
- Hardened adapters & containers: cleaned up `.partial` files on failed atomic saves in `save_pipeline()`, switched `file_checksum()` to streaming `hashlib.file_digest()`, wrapped `ZipFile` in a context manager in `ensure_glove()`, pinned Docker tags (`0.2.1`), added `cap_drop: [ALL]` and `timeout=2` healthchecks, excluded `.env`/`.env.*`/`*.bak` from `.gitignore` and `.dockerignore`, and set `permissions: contents: read` in CI.
- Expanded invariant & unit test coverage to `100.00%` (statements and branches), adding adapter AST boundary checks, frozen core dataclass assertions, harness path invariants, and both `classes_` sign orientations in `mean_svm_coefficients()`.

## [0.2.0] - 2026-11-26

### Added
- Layered architecture separating frozen `fnd/contracts.py`, pure deterministic `fnd/core/` (validation, sanitization, classifier, security), and isolated `fnd/adapters/` (joblib storage, HTTPS downloader, offline `MockFakeNewsPipeline`, optional Keras/GloVe adapter) with AST-enforced boundary tests.
- Defense-in-depth FastAPI middleware: correlation IDs (`X-Request-ID`), latency telemetry (`X-Process-Time-Ms`), OWASP response headers, timing-safe `API_AUTH_TOKEN` (`401`), sliding-window rate limiting (`429`), payload byte cap (`413`), JSON `Content-Type` validation (`415`), and `/healthz` + `/readyz` probes.
- Offline mock mode (`FND_MOCK=1` and CLI `--mock`) for artifact-free demos, tests, and evaluation.
- `<untrusted_context>` sanitization/framing helper (`frame_untrusted_text()`) and HTTPS scheme/host allowlist validation for outbound corpus downloads.
- Reproducible offline evaluation and guardrail scorecard harness (`python -m fnd.eval`).
- Modern `uv` packaging (`pyproject.toml`, `uv.lock`, `Makefile`), `docker-compose.yml`, and strict CI (`ruff`, `mypy`, `pytest --cov`, `fnd.eval`, Docker build).
- Full enterprise documentation: `AGENTS.md`, `GEMINI.md`, `CLAUDE.md`, `.claude/rules/`, `.claude/skills/`, `PLANNING.md`, `ARCHITECTURE.md`, `SECURITY.md`, dual Mermaid architecture diagrams, and MIT `LICENSE`.

### Fixed
- Fixed CLI subparser flag handling so `fnd evaluate --data <path>` and `fnd --data <path> evaluate` both work as documented.
- Eliminated DOM XSS vector in `fnd/static/index.html` by replacing `innerHTML` chip rendering with safe DOM `textContent` nodes.
- Fixed duplicate `urlopen()` call in `scripts/crossdomain_eval.py`.

## [0.1.0] - 2026-08-21

### Added
- Initial TF-IDF (word 1–2 + char 3–5) + calibrated `LinearSVC` classifier (`fnd/model.py`, `fnd/data.py`).
- Word-level linear weight explainability (`explain`), FastAPI wrapper (`fnd/api.py`), self-contained web UI (`fnd/static/index.html`), optional GloVe + Conv1D + LSTM reference (`fnd/deep.py`), `MODEL_CARD.md`, and LIAR cross-domain honesty evaluation (`scripts/crossdomain_eval.py`).
