---
paths:
  - "fnd/adapters/**"
  - "fnd/api.py"
  - "fnd/cli.py"
  - "fnd/static/**"
---

# Adapters, API & CLI Rules

- Keep `fnd/api.py` thin: validate inputs via frozen `fnd/contracts.py` models and delegate inference/explanation to `fnd/core/` and `fnd/adapters/`.
- Preserve OWASP response headers, `X-Request-ID`, `X-Process-Time-Ms`, timing-safe `API_AUTH_TOKEN` (`401`), sliding-window rate limiting (`429`), payload byte caps (`413`), and JSON `Content-Type` enforcement (`415`).
- Keep `/health`, `/healthz`, and `/readyz` unauthenticated for container probes; never leak stack traces in HTTP error responses.
- Outbound downloads in `fnd/adapters/` MUST use `fetch_https_bytes()` (HTTPS + host allowlists on initial and redirected hops, streaming byte caps, 3-attempt bounded retries) and write via `atomic_write_bytes()` (`.partial` cleanup on failure).
- Never interpolate model terms or user text into `innerHTML` in `fnd/static/index.html`; use `document.createElement` and `textContent`.
- CLI flags (`--data`, `--model`, `--seed`, `--test-size`, `--mock`) MUST work both before and after subcommands.
