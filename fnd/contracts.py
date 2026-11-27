"""Framework-free immutable domain contracts and error types for `fnd`."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Label = Literal["FAKE", "REAL"]
POSITIVE_LABEL: Label = "FAKE"


class DataError(RuntimeError):
    """Raised when the corpus or download target is missing, malformed, or unsafe."""


class ModelError(RuntimeError):
    """Raised when a model artifact is unusable or an input document is unclassifiable."""


class ArticleRequest(BaseModel):
    """Validated, immutable article classification request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(
        min_length=1,
        max_length=200_000,
        description="Article title and/or body text",
    )


class TermContribution(BaseModel):
    """Single word-level feature contribution toward FAKE (+) or REAL (-)."""

    model_config = ConfigDict(frozen=True)

    term: str
    weight: float


class PredictionResult(BaseModel):
    """Immutable binary stylometry verdict and calibrated probability."""

    model_config = ConfigDict(frozen=True)

    label: Label
    p_fake: float = Field(ge=0.0, le=1.0)


class ExplanationResult(PredictionResult):
    """Immutable prediction enriched with top word-level feature drivers."""

    model_config = ConfigDict(frozen=True)

    pushed_fake: tuple[TermContribution, ...]
    pushed_real: tuple[TermContribution, ...]


class EvalReport(BaseModel):
    """Immutable held-out evaluation report."""

    model_config = ConfigDict(frozen=True)

    accuracy: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)
    roc_auc: float = Field(ge=0.0, le=1.0)
    confusion: tuple[tuple[int, int], tuple[int, int]]
    detail: str
    cross_val: tuple[float, ...] = ()

    def summary(self) -> str:
        """Render a human-readable evaluation summary."""
        lines = [
            f"accuracy : {self.accuracy:.4f}",
            f"f1({POSITIVE_LABEL}) : {self.f1:.4f}",
            f"roc_auc  : {self.roc_auc:.4f}",
        ]
        if self.cross_val:
            scores = np.asarray(self.cross_val, dtype=float)
            lines.append(f"cv f1    : {scores.mean():.4f} +/- {scores.std():.4f}")
        lines += ["", "confusion matrix [rows=true FAKE,REAL | cols=pred FAKE,REAL]:"]
        lines += [f"  {list(row)}" for row in self.confusion]
        lines += ["", self.detail]
        return "\n".join(lines)


class HealthStatus(BaseModel):
    """Immutable health/readiness probe payload."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "degraded"]
    mode: Literal["live", "mock"]
    model_loaded: bool


class EvalScorecard(BaseModel):
    """Immutable offline benchmark and guardrail scorecard."""

    model_config = ConfigDict(frozen=True)

    mode: Literal["tfidf", "mock"]
    samples: int = Field(ge=1)
    accuracy: float = Field(ge=0.0, le=1.0)
    f1_fake: float = Field(ge=0.0, le=1.0)
    roc_auc: float = Field(ge=0.0, le=1.0)
    guardrail_pass_rate: float = Field(ge=0.0, le=1.0)
    guardrails_passed: int = Field(ge=0)
    guardrails_total: int = Field(ge=1)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
