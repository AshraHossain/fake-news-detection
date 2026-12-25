---
name: fnd-smoke-test
description: >-
  Verify the Fake News Detection CLI, FastAPI HTTP endpoints, OWASP security
  guardrails, and deterministic offline evaluation scorecard without network
  access or live artifacts.
---

# Fake News Detection Offline Smoke Test

Run this workflow after code changes to verify all entrypoints and security guardrails end-to-end offline.

## 1. Static Quality & Type Gate
```bash
make lint
make typecheck
```

## 2. Offline Unit, Integration & Invariant Test Suite
```bash
make test
```
Verify branch coverage is `>= 90%` (target `>= 95%`) with zero warnings or skipped offline tests.

## 3. Deterministic Evaluation & Guardrail Scorecard
```bash
make eval
uv run python -m fnd.eval --json
```
Confirm `guardrail_pass_rate == 1.0` (`11/11` checks) and held-out synthetic accuracy/F1/ROC-AUC exceed `0.95`.

## 4. CLI Offline Mock Verification
```bash
uv run python -m fnd.cli predict --mock --text "SHOCKING: secret plot revealed that officials refuse to report."
uv run python -m fnd.cli explain --mock --text "The committee said Monday officials reported quarterly figures."
```
Verify valid JSON output with `label`, `p_fake`, `pushed_fake`, and `pushed_real`.

## 5. Local Trained Artifact Check (Optional, if `data/news.csv` and `artifacts/baseline.joblib` exist)
```bash
uv run python -m fnd.cli evaluate --data data/news.csv
uv run python scripts/crossdomain_eval.py
```
