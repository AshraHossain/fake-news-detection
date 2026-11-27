# Changelog

All notable changes to `fake-news-detection` are documented in this file.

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
