"""Backward-compatible facade over `fnd.core.classifier` and `fnd.adapters.storage`."""

from __future__ import annotations

from fnd.adapters.storage import DEFAULT_MODEL_PATH, load_pipeline, save_pipeline
from fnd.contracts import (
    POSITIVE_LABEL,
    EvalReport,
    ExplanationResult,
    ModelError,
    PredictionResult,
    TermContribution,
)
from fnd.core.classifier import (
    DECISION_THRESHOLD,
    build_pipeline,
    evaluate_pipeline,
    explain_document,
    mean_svm_coefficients,
    predict_documents,
    train_pipeline,
)

Report = EvalReport
train = train_pipeline
evaluate = evaluate_pipeline
save = save_pipeline
load = load_pipeline
predict = predict_documents
explain = explain_document

__all__ = [
    "DECISION_THRESHOLD",
    "DEFAULT_MODEL_PATH",
    "POSITIVE_LABEL",
    "EvalReport",
    "ExplanationResult",
    "ModelError",
    "PredictionResult",
    "Report",
    "TermContribution",
    "build_pipeline",
    "evaluate",
    "explain",
    "load",
    "mean_svm_coefficients",
    "predict",
    "save",
    "train",
]
