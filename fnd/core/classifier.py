"""Pure deterministic TF-IDF + calibrated LinearSVC training, evaluation, and explainability."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Protocol

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from fnd.contracts import (
    POSITIVE_LABEL,
    EvalReport,
    ExplanationResult,
    Label,
    ModelError,
    PredictionResult,
    TermContribution,
)
from fnd.core.validation import Split, validate_documents

DECISION_THRESHOLD: float = 0.5


class ClassifierProtocol(Protocol):
    """Minimal scikit-learn-compatible classifier surface."""

    classes_: Any

    def predict(self, documents: Sequence[str]) -> Any: ...

    def predict_proba(self, documents: Sequence[str]) -> Any: ...


class CustomExplainableProtocol(ClassifierProtocol, Protocol):
    """Optional protocol for deterministic offline doubles providing term contributions."""

    def explain_terms(self, document: str) -> list[tuple[str, float]]: ...


def build_pipeline(seed: int = 42) -> Pipeline:
    """Word + character n-gram TF-IDF into a probability-calibrated linear SVM.

    Character n-grams cost little at this corpus size and keep the model honest
    against spacing tricks and misspellings that shatter word tokens.
    """
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=100_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    lowercase=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=100_000,
                    sublinear_tf=True,
                    lowercase=True,
                ),
            ),
        ]
    )
    classifier = CalibratedClassifierCV(
        LinearSVC(C=1.0, class_weight="balanced", random_state=seed),
        cv=5,
        method="sigmoid",
    )
    return Pipeline([("features", features), ("classifier", classifier)])


def train_pipeline(
    split: Split, seed: int = 42, cross_validate: bool = False
) -> tuple[Pipeline, EvalReport]:
    """Fit on the training partition and score against the held-out partition."""
    pipeline = build_pipeline(seed=seed)
    pipeline.fit(split.x_train, split.y_train)

    scores: list[float] = []
    if cross_validate:
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        scores = cross_val_score(
            build_pipeline(seed=seed),
            split.x_train,
            split.y_train,
            cv=folds,
            scoring="f1_macro",
            n_jobs=-1,
        ).tolist()

    return pipeline, evaluate_pipeline(pipeline, split.x_test, split.y_test, cross_val=scores)


def evaluate_pipeline(
    pipeline: ClassifierProtocol,
    documents: Iterable[str],
    labels: Iterable[str],
    cross_val: Sequence[float] = (),
) -> EvalReport:
    """Score a fitted pipeline against labelled documents."""
    doc_list = list(documents)
    label_list = list(labels)
    predictions = pipeline.predict(doc_list)
    class_order = list(pipeline.classes_)
    positive_column = class_order.index(POSITIVE_LABEL)
    probabilities = pipeline.predict_proba(doc_list)[:, positive_column]
    truth = [1 if label == POSITIVE_LABEL else 0 for label in label_list]
    matrix = confusion_matrix(label_list, predictions, labels=["FAKE", "REAL"])
    confusion_tuple: tuple[tuple[int, int], tuple[int, int]] = (
        (int(matrix[0][0]), int(matrix[0][1])),
        (int(matrix[1][0]), int(matrix[1][1])),
    )

    return EvalReport(
        accuracy=float(accuracy_score(label_list, predictions)),
        f1=float(f1_score(label_list, predictions, pos_label=POSITIVE_LABEL)),
        roc_auc=float(roc_auc_score(truth, probabilities)),
        confusion=confusion_tuple,
        detail=str(classification_report(label_list, predictions, digits=4)),
        cross_val=tuple(float(score) for score in cross_val),
    )


def predict_documents(
    pipeline: ClassifierProtocol, documents: Sequence[str]
) -> list[PredictionResult]:
    """Classify documents into immutable PredictionResult contracts."""
    cleaned = validate_documents(documents)
    positive_column = list(pipeline.classes_).index(POSITIVE_LABEL)
    probabilities = pipeline.predict_proba(cleaned)[:, positive_column]
    results: list[PredictionResult] = []
    for probability in probabilities:
        p_fake = round(float(probability), 4)
        label: Label = POSITIVE_LABEL if probability >= DECISION_THRESHOLD else "REAL"
        results.append(PredictionResult(label=label, p_fake=p_fake))
    return results


def mean_svm_coefficients(classifier: CalibratedClassifierCV) -> np.ndarray:
    """Average the wrapped LinearSVC weights across the calibration folds.

    CalibratedClassifierCV keeps one fitted LinearSVC per fold; the raw margin
    weights live on each `.estimator`, not on the calibrator. Averaging them
    recovers a single linear direction pointing toward the positive class.
    """
    try:
        rows = [np.ravel(cc.estimator.coef_) for cc in classifier.calibrated_classifiers_]
    except AttributeError as exc:  # not a linear base estimator
        raise ModelError("model is not linear; explanation is unavailable") from exc
    coefficients: np.ndarray = np.mean(rows, axis=0)
    # LinearSVC on 2 classes has one row oriented toward classes_[1]; flip if
    # FAKE is classes_[0] so a positive weight always means "pushes toward FAKE".
    if list(classifier.classes_).index(POSITIVE_LABEL) == 0:
        coefficients = -coefficients
    return coefficients


def explain_document(
    pipeline: Any,
    document: str,
    top_k: int = 8,
) -> ExplanationResult:
    """Return immutable explanation showing word features pushing FAKE (+) or REAL (-)."""
    cleaned = validate_documents([document])

    if hasattr(pipeline, "explain_terms"):
        contributions: list[tuple[str, float]] = list(pipeline.explain_terms(cleaned[0]))
    else:
        features: FeatureUnion = pipeline.named_steps["features"]
        clf: CalibratedClassifierCV = pipeline.named_steps["classifier"]
        vector = features.transform(cleaned)
        coefficients = mean_svm_coefficients(clf)
        names = features.get_feature_names_out()
        row = vector.tocoo()
        contributions = [
            (str(names[col]).split("__", 1)[1], float(vector[0, col] * coefficients[col]))
            for col in row.col
            if str(names[col]).startswith("word__")
        ]

    contributions.sort(key=lambda pair: pair[1])
    pushed_real = tuple(
        TermContribution(term=term, weight=round(weight, 4))
        for term, weight in contributions[:top_k]
        if weight < 0
    )
    pushed_fake = tuple(
        TermContribution(term=term, weight=round(weight, 4))
        for term, weight in reversed(contributions[-top_k:])
        if weight > 0
    )
    verdict = predict_documents(pipeline, [document])[0]
    return ExplanationResult(
        label=verdict.label,
        p_fake=verdict.p_fake,
        pushed_fake=pushed_fake,
        pushed_real=pushed_real,
    )


def compute_latency_percentiles(latencies_ms: Sequence[float]) -> tuple[float, float]:
    """Compute deterministic (p50, p95) latency in milliseconds."""
    if not latencies_ms:
        return (0.0, 0.0)
    arr = np.asarray(latencies_ms, dtype=float)
    p50 = round(float(np.percentile(arr, 50)), 3)
    p95 = round(float(np.percentile(arr, 95)), 3)
    return (p50, p95)
