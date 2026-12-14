# Graph Report - fake-news-detection  (2026-12-13)

## Corpus Check
- Corpus is ~16,794 words - fits in a single context window. You may not need a graph.

## Summary
- 386 nodes · 742 edges · 20 communities (15 shown, 5 thin omitted)
- Extraction: 96% EXTRACTED · 4% INFERRED · 0% AMBIGUOUS · INFERRED: 29 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- Contracts & Classifier Core
- Classifier Protocols
- Corpus Validation & Deep Adapter
- Security Middleware & Rate Limiter
- CLI & Offline Mock Pipeline
- FastAPI Service & Health Probes
- AST & Harness Invariant Tests
- Live Artifact Tests
- Storage & Adapter Tests
- CLI & Eval Integration Tests
- Project Overview & README
- Release Changelog
- Offline Smoke Test Skill
- Adapters & API Rules
- Core & Contracts Rules
- Testing & Eval Rules
- Package Metadata
- Architecture & Governance Docs
- Model Card & Domain Limits
- CI Workflow

## God Nodes (most connected - your core abstractions)
1. `create_app()` - 35 edges
2. `DataError` - 16 edges
3. `test_deep_keras_adapter_offline_with_mocked_tensorflow()` - 16 edges
4. `Fake News Detection` - 16 edges
5. `MockFakeNewsPipeline` - 14 edges
6. `run_evaluation()` - 13 edges
7. `validate_https_url()` - 13 edges
8. `ModelError` - 12 edges
9. `explain_document()` - 12 edges
10. `predict_documents()` - 12 edges

## Surprising Connections (you probably didn't know these)
- `ArticleRequest` --calls--> `test_contract_immutability_and_bounds()`  [EXTRACTED]
  fnd/contracts.py → tests/test_core.py
- `PredictionResult` --calls--> `test_api_live_mode_missing_and_loaded_artifact()`  [EXTRACTED]
  fnd/contracts.py → tests/test_api.py
- `PredictionResult` --calls--> `test_contract_immutability_and_bounds()`  [EXTRACTED]
  fnd/contracts.py → tests/test_core.py
- `Split` --calls--> `test_split_validation_and_stratification()`  [EXTRACTED]
  fnd/core/validation.py → tests/test_core.py
- `MockFakeNewsPipeline` --calls--> `test_mock_fake_news_pipeline_predict_and_explain()`  [EXTRACTED]
  fnd/adapters/mock_model.py → tests/test_adapters.py

## Import Cycles
- None detected.

## Communities (20 total, 5 thin omitted)

### Community 0 - "Contracts & Classifier Core"
Cohesion: 0.07
Nodes (54): ArticleRequest, EvalReport, EvalScorecard, ExplanationResult, ModelError, PredictionResult, TermContribution, load_pipeline() (+46 more)

### Community 10 - "Classifier Protocols"
Cohesion: 0.28
Nodes (6): ClassifierProtocol, CustomExplainableProtocol, Any, Protocol, Minimal scikit-learn-compatible classifier surface., Optional protocol for deterministic offline doubles providing term…

### Community 2 - "Corpus Validation & Deep Adapter"
Cohesion: 0.06
Nodes (50): DataError, Split, build_model(), ensure_glove(), load_embeddings(), train(), download_corpus(), load_frame() (+42 more)

### Community 3 - "Security Middleware & Rate Limiter"
Cohesion: 0.08
Nodes (32): SlidingWindowRateLimiter, _attach_security_headers(), guardrails_middleware(), finalize(), extract_presented_token(), is_json_content_type(), sanitize_request_id(), verify_token() (+24 more)

### Community 4 - "CLI & Offline Mock Pipeline"
Cohesion: 0.13
Nodes (25): MockFakeNewsPipeline, build_parser(), cmd_deep_train(), cmd_download(), cmd_eval(), cmd_evaluate(), cmd_explain(), cmd_predict() (+17 more)

### Community 5 - "FastAPI Service & Health Probes"
Cohesion: 0.09
Nodes (32): HealthStatus, create_app(), explain(), get_pipeline(), health(), healthz(), predict(), _probe_ready() (+24 more)

### Community 11 - "AST & Harness Invariant Tests"
Cohesion: 0.30
Nodes (11): _iter_imported_modules(), test_adapters_never_import_web_framework_modules(), test_agent_instruction_and_skill_paths_are_normalized(), test_all_contract_models_are_frozen(), test_contracts_and_core_never_import_framework_or_io_modules(), test_core_dataclasses_are_frozen(), test_web_ui_does_not_use_innerhtml_interpolation(), _uses_os_environ() (+3 more)

### Community 14 - "Live Artifact Tests"
Cohesion: 0.40
Nodes (4): test_live_trained_artifact_and_corpus_roundtrip(), live, Live tests requiring local corpus/artifacts (excluded by default via `-m 'not…, Exercise the real `news.csv` corpus and saved `baseline.joblib` when explicitly…

### Community 6 - "Storage & Adapter Tests"
Cohesion: 0.07
Nodes (19): file_checksum(), save_pipeline(), checksum(), test_deep_keras_adapter_offline_with_mocked_tensorflow(), save(), test_downloader_load_frame_and_mocked_network(), test_mock_fake_news_pipeline_predict_and_explain(), test_storage_save_load_checksum_and_errors() (+11 more)

### Community 8 - "CLI & Eval Integration Tests"
Cohesion: 0.30
Nodes (13): main(), test_cli_deep_train_command_mocked(), save(), test_cli_full_offline_lifecycle_and_subparser_flags(), test_crossdomain_eval_script_offline(), test_eval_runner_modes_and_cli_entry(), CaptureFixture, DataFrame (+5 more)

### Community 1 - "Project Overview & README"
Cohesion: 0.18
Nodes (13): Docker, Fake News Detection, HTTP API, Known limits, Layout, Provenance, Results, Usage (+5 more)

### Community 12 - "Release Changelog"
Cohesion: 0.22
Nodes (8): [0.1.0] - 2026-08-21, [0.2.0] - 2026-11-26, [0.2.1] - 2026-12-13, Added, Added, Changed, Changelog, Fixed

### Community 13 - "Offline Smoke Test Skill"
Cohesion: 0.29
Nodes (6): 1. Static Quality & Type Gate, 2. Offline Unit, Integration & Invariant Test Suite, 3. Deterministic Evaluation & Guardrail Scorecard, 4. CLI Offline Mock Verification, 5. Local Trained Artifact Check (Optional, if `data/news.csv` and `artifacts/baseline.joblib` exist), Fake News Detection Offline Smoke Test

### Community 7 - "Architecture & Governance Docs"
Cohesion: 0.07
Nodes (29): Architecture — Fake News Detection (`fnd`), Key Design Decisions, Layer Responsibilities & Dependency Direction, Layered System Architecture, Runtime Request Choreography, AGENTS.md — Fake News Detection (`fnd`), Inherited Standards (Global + Repo), Module Layout (+21 more)

### Community 9 - "Model Card & Domain Limits"
Cohesion: 0.17
Nodes (12): Cross-domain (LIAR, 1,279 short political claims), Ethical considerations, Explainability, In-domain (news.csv held-out test, 1,261 articles), Intended use, Maintenance, Metrics, Model Card — Fake News Detector (+4 more)

## Knowledge Gaps
- **55 isolated node(s):** `Docker`, `HTTP API`, `Known limits`, `Layout`, `Provenance` (+50 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 182 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Fake News Detection` connect `Project Overview & README` to `Contracts & Classifier Core`, `Corpus Validation & Deep Adapter`, `CLI & Offline Mock Pipeline`, `Architecture & Governance Docs`?**
  _High betweenness centrality (0.250) - this node is a cross-community bridge._
- **Why does `create_app()` connect `FastAPI Service & Health Probes` to `Contracts & Classifier Core`, `Corpus Validation & Deep Adapter`, `Security Middleware & Rate Limiter`, `CLI & Offline Mock Pipeline`?**
  _High betweenness centrality (0.072) - this node is a cross-community bridge._
- **Why does `MockFakeNewsPipeline` connect `CLI & Offline Mock Pipeline` to `Contracts & Classifier Core`, `FastAPI Service & Health Probes`, `Storage & Adapter Tests`?**
  _High betweenness centrality (0.061) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `create_app()` (e.g. with `ModelError` and `PredictionResult`) actually correct?**
  _`create_app()` has 4 INFERRED edges - model-reasoned connections that need verification._
- **Are the 2 inferred relationships involving `DataError` (e.g. with `Split` and `run_guardrail_checks()`) actually correct?**
  _`DataError` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Docker`, `HTTP API`, `Known limits` to the rest of the system?**
  _55 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Contracts & Classifier Core` be split into smaller, more focused modules?**
  _Cohesion score 0.06768905341089371 - nodes in this community are weakly interconnected._