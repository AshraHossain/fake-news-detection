# Graph Report - fake-news-detection  (2026-12-13)

## Corpus Check
- 44 files · ~17,406 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 393 nodes · 748 edges · 21 communities (16 shown, 5 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 29 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `88211c76`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- model.py
- Fake News Detection
- contracts.py
- test_core.py
- cli.py
- create_app
- test_deep_keras_adapter_offline_with_mocked_tensorflow
- PLANNING.md — Fake News Detection (`fnd`)
- test_cli_and_eval.py
- Model Card — Fake News Detector
- eval.py
- test_invariants.py
- [0.2.0] - 2026-11-26
- Fake News Detection Offline Smoke Test
- test_live.py
- adapters-and-api.md
- core-and-contracts.md
- testing-and-eval.md
- CI Workflow
- fake-news-detection
- Task Plan — Repository Standardization & Refactoring (`fake-news-detection`)

## God Nodes (most connected - your core abstractions)
1. `create_app()` - 35 edges
2. `DataError` - 16 edges
3. `test_deep_keras_adapter_offline_with_mocked_tensorflow()` - 16 edges
4. `Fake News Detection` - 16 edges
5. `MockFakeNewsPipeline` - 14 edges
6. `validate_https_url()` - 13 edges
7. `run_evaluation()` - 13 edges
8. `build_parser()` - 12 edges
9. `ModelError` - 12 edges
10. `predict_documents()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `test_downloader_load_frame_and_mocked_network()` --calls--> `download_corpus()`  [EXTRACTED]
  tests/test_adapters.py → fnd/adapters/downloader.py
- `test_downloader_load_frame_and_mocked_network()` --calls--> `load_frame()`  [EXTRACTED]
  tests/test_adapters.py → fnd/adapters/downloader.py
- `test_mock_fake_news_pipeline_predict_and_explain()` --calls--> `MockFakeNewsPipeline`  [EXTRACTED]
  tests/test_adapters.py → fnd/adapters/mock_model.py
- `test_storage_save_load_checksum_and_errors()` --calls--> `load_pipeline()`  [EXTRACTED]
  tests/test_adapters.py → fnd/adapters/storage.py
- `test_cli_deep_train_command_mocked()` --calls--> `main()`  [EXTRACTED]
  tests/test_cli_and_eval.py → fnd/cli.py

## Import Cycles
- None detected.

## Communities (21 total, 5 thin omitted)

### Community 0 - "model.py"
Cohesion: 0.08
Nodes (38): BaseModel, CalibratedClassifierCV, EvalReport, ExplanationResult, ModelError, PredictionResult, Raised when a model artifact is unusable or an input document is unclassifiable., Single word-level feature contribution toward FAKE (+) or REAL (-). (+30 more)

### Community 1 - "Fake News Detection"
Cohesion: 0.18
Nodes (13): Conv1D-LSTM Classifier, fake-news Corpus (lutzhamel), GeeksforGeeks Fake News Detection Walkthrough, LinearSVC Classifier, Docker, Fake News Detection, HTTP API, Known limits (+5 more)

### Community 2 - "contracts.py"
Cohesion: 0.07
Nodes (42): build_model(), ensure_glove(), load_embeddings(), Any, ndarray, Path, Optional GloVe + Conv1D + LSTM adapter mirroring the TensorFlow walkthrough.…, Fit the deep model with EarlyStopping to prevent flat-epoch overfitting. (+34 more)

### Community 3 - "test_core.py"
Cohesion: 0.08
Nodes (32): _attach_security_headers(), guardrails_middleware(), finalize(), Pure deterministic core logic for fake-news-detection., extract_presented_token(), is_json_content_type(), Pure security primitives: timing-safe auth, sliding-window rate limiter, and…, Record a hit if under quota within the sliding window; otherwise reject. (+24 more)

### Community 4 - "cli.py"
Cohesion: 0.22
Nodes (20): ArgumentParser, build_parser(), cmd_deep_train(), cmd_download(), cmd_eval(), cmd_evaluate(), cmd_explain(), cmd_predict() (+12 more)

### Community 5 - "create_app"
Cohesion: 0.10
Nodes (31): FastAPI, load_pipeline(), Any, Load a persisted classifier and verify it exposes `predict_proba`., create_app(), explain(), get_pipeline(), health() (+23 more)

### Community 6 - "test_deep_keras_adapter_offline_with_mocked_tensorflow"
Cohesion: 0.07
Nodes (19): file_checksum(), Path, Pipeline, Persist a fitted scikit-learn pipeline atomically via a temporary file., Compute SHA-256 hex digest of a file in constant memory., save_pipeline(), checksum(), Path (+11 more)

### Community 7 - "PLANNING.md — Fake News Detection (`fnd`)"
Cohesion: 0.07
Nodes (29): Architecture — Fake News Detection (`fnd`), Key Design Decisions, Layer Responsibilities & Dependency Direction, Layered System Architecture, Runtime Request Choreography, AGENTS.md — Fake News Detection (`fnd`), Inherited Standards (Global + Repo), Module Layout (+21 more)

### Community 8 - "test_cli_and_eval.py"
Cohesion: 0.18
Nodes (18): CaptureFixture, fixture, make_synthetic_frame(), DataFrame, Shared deterministic offline fixtures for fake-news-detection tests., Build a deterministic separable FAKE/REAL DataFrame for offline tests., Return a fresh copy of the deterministic synthetic corpus., synthetic_frame() (+10 more)

### Community 9 - "Model Card — Fake News Detector"
Cohesion: 0.17
Nodes (12): Cross-domain (LIAR, 1,279 short political claims), Ethical considerations, Explainability, In-domain (news.csv held-out test, 1,261 articles), Intended use, Maintenance, Metrics, Model Card — Fake News Detector (+4 more)

### Community 10 - "eval.py"
Cohesion: 0.08
Nodes (31): MockFakeNewsPipeline, ndarray, Deterministic offline mock classifier (`FND_MOCK=1`) requiring zero trained…, Deterministic zero-artifact lexical classifier for offline demos, CI, and tests., Return calibrated-like probabilities shaped `(n_samples, 2)` for `[FAKE, REAL]`., Return predicted class labels (`FAKE` or `REAL`)., Return deduplicated lexical contributions matching `explain_document` sign…, EvalScorecard (+23 more)

### Community 11 - "test_invariants.py"
Cohesion: 0.30
Nodes (11): _iter_imported_modules(), Path, unit, Architectural layering and immutability invariant tests (AST-enforced)., test_adapters_never_import_web_framework_modules(), test_agent_instruction_and_skill_paths_are_normalized(), test_all_contract_models_are_frozen(), test_contracts_and_core_never_import_framework_or_io_modules() (+3 more)

### Community 12 - "[0.2.0] - 2026-11-26"
Cohesion: 0.29
Nodes (6): [0.1.0] - 2026-08-21, [0.2.0] - 2026-11-26, Added, Added, Changelog, Fixed

### Community 13 - "Fake News Detection Offline Smoke Test"
Cohesion: 0.29
Nodes (6): 1. Static Quality & Type Gate, 2. Offline Unit, Integration & Invariant Test Suite, 3. Deterministic Evaluation & Guardrail Scorecard, 4. CLI Offline Mock Verification, 5. Local Trained Artifact Check (Optional, if `data/news.csv` and `artifacts/baseline.joblib` exist), Fake News Detection Offline Smoke Test

### Community 14 - "test_live.py"
Cohesion: 0.40
Nodes (4): live, Live tests requiring local corpus/artifacts (excluded by default via `-m 'not…, Exercise the real `news.csv` corpus and saved `baseline.joblib` when explicitly…, test_live_trained_artifact_and_corpus_roundtrip()

### Community 20 - "Task Plan — Repository Standardization & Refactoring (`fake-news-detection`)"
Cohesion: 0.22
Nodes (8): Audit Findings, Critical, Decisions, File-by-File Refactoring Plan (TDD Order), Goal, High, Medium / Low, Task Plan — Repository Standardization & Refactoring (`fake-news-detection`)

## Knowledge Gaps
- **60 isolated node(s):** `fake-news-detection`, `Adapters, API & CLI Rules`, `Core & Contracts Rules`, `Testing & Evaluation Rules`, `1. Static Quality & Type Gate` (+55 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 188 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Fake News Detection` connect `Fake News Detection` to `model.py`, `contracts.py`, `cli.py`, `create_app`, `PLANNING.md — Fake News Detection (`fnd`)`?**
  _High betweenness centrality (0.242) - this node is a cross-community bridge._
- **Why does `create_app()` connect `create_app` to `model.py`, `eval.py`, `test_core.py`?**
  _High betweenness centrality (0.070) - this node is a cross-community bridge._
- **Why does `MockFakeNewsPipeline` connect `eval.py` to `cli.py`, `create_app`, `test_deep_keras_adapter_offline_with_mocked_tensorflow`?**
  _High betweenness centrality (0.059) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `create_app()` (e.g. with `ArticleRequest` and `ExplanationResult`) actually correct?**
  _`create_app()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `DataError` (e.g. with `Split` and `run_guardrail_checks()`) actually correct?**
  _`DataError` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `fake-news-detection`, `Adapters, API & CLI Rules`, `Core & Contracts Rules` to the rest of the system?**
  _60 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `model.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0824524312896406 - nodes in this community are weakly interconnected._