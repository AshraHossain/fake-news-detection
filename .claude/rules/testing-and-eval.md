---
paths:
  - "tests/**"
  - "fnd/eval.py"
  - "scripts/**"
---

# Testing & Evaluation Rules

- Default `pytest` runs MUST be 100% offline, deterministic, and sleep-free (`addopts = "-m 'not live'"`).
- Mark every test with `@pytest.mark.unit`, `@pytest.mark.integration`, or `@pytest.mark.live`.
- Maintain `>= 80%` branch coverage per module (target `95–100%` total) via `make test`.
- Keep `tests/test_invariants.py` enforcing AST import boundaries for `fnd/contracts.py` and `fnd/core/`.
- Keep `fnd/eval.py` deterministic and offline-runnable so `make check` and CI verify accuracy, F1, ROC-AUC, guardrail pass rate, and p50/p95 latency without network access.
