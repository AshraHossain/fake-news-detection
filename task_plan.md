# Task Plan — Repository Standardization & Refactoring (`fake-news-detection`)

## Goal
Standardize agent instructions/skills for Antigravity (`agy`), close security/container/invariant gaps identified during the read-only codebase audit, and execute minimal, test-driven refactorings (`/ponytail` + `/tdd`) while keeping `make check` green with 100% offline deterministic verification.

## Audit Findings

### Critical
- [x] **C1 — Symlinked skill/rule directories & duplicated instruction files (`AGENTS.md`, `GEMINI.md`, `CLAUDE.md`, `.agents/`, `.claude/`):** `AGENTS.md`, `GEMINI.md`, and `CLAUDE.md` were three distinct regular files, and `.agents/rules` + `.agents/skills` were symlinked directories pointing into `.claude/`, violating the global rule against symlinked skill directories and reversing canonical ownership. *(Resolved in Phase 1)*
- [x] **C2 — Missing `.env` / secret-file exclusions in `.gitignore` and `.dockerignore`:** Neither `.gitignore` nor `.dockerignore` excludes `.env`, `.env.*`, or `*.bak`, creating a risk of accidental secret commits or baking local `.env` files into Docker build contexts.

### High
- [x] **H1 — Internal filesystem path disclosure & wrong HTTP status (`422` vs `503`) on missing model artifact (`fnd/api.py`):** When `get_pipeline()` raises `ModelError` (e.g., missing `baseline.joblib`), `POST /predict` and `POST /explain` return `422 Unprocessable Entity` with the local filesystem path in `detail` instead of `503 Service Unavailable` with a sanitized message; `/readyz` and `/health` also leak the local artifact path in `detail`.
- [x] **H2 — Unvalidated `X-Request-ID` reflection (`fnd/api.py`, `fnd/core/security.py`):** Incoming `X-Request-ID` headers are echoed verbatim into response headers without length/character validation (header/log injection vector).
- [x] **H3 — Unbounded in-memory client map in `SlidingWindowRateLimiter` (`fnd/core/security.py`):** `self._events` never evicts expired client buckets, allowing unbounded memory growth under rotating client IPs.
- [x] **H4 — Missing container privilege drop & `:latest` tags (`docker-compose.yml`, `Dockerfile`, `Makefile`, `README.md`):** `docker-compose.yml` lacks `cap_drop: ["ALL"]` and uses `image: fnd-api:latest`; `Dockerfile` & `docker-compose.yml` `HEALTHCHECK` `urlopen()` calls omit an explicit `timeout=2`; `Makefile` tags images `:latest` instead of pinned version `0.2.0`.
- [x] **H5 — Unenforced adapter-layer AST boundary & untested `classes_` sign-orientation branch (`tests/test_invariants.py`, `tests/test_core.py`):** `ARCHITECTURE.md` forbids `fastapi`/`starlette`/`uvicorn` inside `fnd/adapters/`, but `tests/test_invariants.py` only checks `contracts.py` and `core/`; `fnd/core/classifier.py` line `173->175` (when `FAKE` is `classes_[1]`) is the sole uncovered branch (`99.89%`).

### Medium / Low
- [x] **M1 — Missing least-privilege `permissions` in CI (`.github/workflows/ci.yml`):** Workflow omits explicit top-level `permissions: contents: read`.
- [x] **M2 — Resource cleanup & constant-memory hashing in adapters (`fnd/adapters/storage.py`, `fnd/adapters/deep_keras.py`, `fnd/adapters/downloader.py`):** `ZipFile` in `ensure_glove()` is not wrapped in a `with` context manager; failed atomic writes should clean up `.partial` files; `file_checksum()` loads whole files into memory instead of using stdlib `hashlib.file_digest()`.
- [x] **M3 — Documentation & knowledge graph alignment (`SECURITY.md`, `README.md`, `graphify-out/`):** Sync `SECURITY.md` with sanitized `503`/`X-Request-ID`/bounded limiter controls, align Docker tag examples in `README.md`, and refresh `graphify-out/` after structural edits.

## File-by-File Refactoring Plan (TDD Order)
1. **`.gitignore` & `.dockerignore`** *(C2)*: Add `.env`, `.env.*`, `*.bak` (and `.coverage`, `htmlcov/`, `task_plan.md`, `docker-compose*.yml`, `Dockerfile*` to `.dockerignore`).
2. **`fnd/core/security.py` + `tests/test_core.py`** *(H2, H3)*:
   - Add failing unit tests for `sanitize_request_id()` (valid IDs preserved, oversized/CRLF/unsafe IDs rejected -> `None`) and `SlidingWindowRateLimiter` expired-bucket eviction when client count exceeds `max_clients`.
   - Implement minimal stdlib helpers in `fnd/core/security.py`.
3. **`fnd/api.py` + `tests/test_api.py`** *(H1, H2)*:
   - Add failing integration tests verifying: (a) missing model on `POST /predict` and `POST /explain` returns `503` without leaking filesystem paths, (b) `/readyz` & `/health` return `503` without leaking filesystem paths, and (c) unsafe `X-Request-ID` headers are replaced with a generated UUID.
   - Update `fnd/api.py` to separate `_require_pipeline()` (`503`, generic `"model artifact unavailable"`) from input `ModelError` (`422`), and validate `X-Request-ID` via `sanitize_request_id()`.
4. **`fnd/adapters/storage.py`, `fnd/adapters/deep_keras.py`, `fnd/adapters/downloader.py` + `tests/test_adapters.py`** *(M2)*:
   - Add/extend unit tests covering `.partial` cleanup on write failure and `file_checksum()` streaming digest.
   - Use `hashlib.file_digest(fh, "sha256")`, `with zipfile.ZipFile(...)`, and `try/except` cleanup of `.partial` temp files.
5. **`tests/test_core.py` & `tests/test_invariants.py`** *(H5)*:
   - Add unit test covering `mean_svm_coefficients()` for both `classes_ = ("FAKE", "REAL")` and `classes_ = ("REAL", "FAKE")` (achieves 100% branch coverage).
   - Add AST invariant tests in `tests/test_invariants.py` verifying: (a) `fnd/adapters/` never imports `fastapi`/`starlette`/`uvicorn`, (b) all `@dataclass` types in `fnd/core/` are frozen, and (c) no skill directories under `.agents/skills/` or `.claude/skills/` are symlinks.
6. **`Dockerfile`, `docker-compose.yml`, `Makefile`, `.github/workflows/ci.yml`, `SECURITY.md`, `README.md`** *(H4, M1, M3)*:
   - Add `timeout=2` to `HEALTHCHECK` `urlopen()` calls; add `cap_drop: [ALL]` and pinned `0.2.0` image tag in `docker-compose.yml` & `Makefile`; add `permissions: contents: read` to `ci.yml`; sync `SECURITY.md` and `README.md`.
7. **Final Verification & Knowledge Graph**:
   - Run `make check`, CLI smoke tests, broken-symlink check, secret scan, `git status` / `git diff --stat`, and refresh `graphify-out/` if available.

## Decisions
- **Keep `httpx2` in `[dependency-groups] dev`:** Confirmed installed and required by Starlette 1.x `TestClient`; no dependency churn needed.
- **Keep `fnd/adapters/downloader.py` `response.read()` signature compatible:** Preserves existing offline test doubles without speculative streaming wrappers; Ponytail minimal fix adds `.partial` cleanup and `ZipFile` context manager.
- **Pin Docker tags to `0.2.0` (matching `pyproject.toml`):** Eliminates `:latest` tags in `docker-compose.yml` and `Makefile` while keeping base images (`ghcr.io/astral-sh/uv:python3.12-bookworm-slim`, `python:3.12-slim-bookworm`) reproducible and already CI-verified.
- **Ceiling note on `SlidingWindowRateLimiter`:** In-memory dict with `max_clients=10_000` stale-bucket pruning; move to Redis/gateway rate limiting when horizontally scaling beyond one process.
