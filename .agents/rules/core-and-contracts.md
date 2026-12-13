---
paths:
  - "fnd/contracts.py"
  - "fnd/core/**"
---

# Core & Contracts Rules

- `fnd/contracts.py` and `fnd/core/` MUST remain pure, deterministic, and side-effect free.
- NEVER import `fastapi`, `starlette`, `uvicorn`, `urllib`, `joblib`, `tensorflow`, or `os.environ` inside `fnd/contracts.py` or `fnd/core/`.
- All Pydantic models MUST set `model_config = ConfigDict(frozen=True)` and use immutable collections (`tuple`, `frozenset`) instead of mutable `list`/`dict` fields.
- All dataclasses MUST use `@dataclass(frozen=True)`.
- Keep classification thresholds (`DECISION_THRESHOLD`), text sanitization, `<untrusted_context>` framing, URL allowlist validation, and latency percentile calculations in pure functions covered by `@pytest.mark.unit` tests.
