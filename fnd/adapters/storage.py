"""Atomic persistence and SHA-256 checksum utilities for trained pipelines."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from fnd.contracts import ModelError

DEFAULT_MODEL_PATH: Path = (
    Path(__file__).resolve().parent.parent.parent / "artifacts" / "baseline.joblib"
)


def save_pipeline(pipeline: Pipeline, path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Persist a fitted scikit-learn pipeline atomically via a temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".partial")
    try:
        joblib.dump(pipeline, tmp, compress=3)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def load_pipeline(path: Path = DEFAULT_MODEL_PATH) -> Any:
    """Load a persisted classifier and verify it exposes `predict_proba`."""
    target = Path(path)
    if not target.exists():
        raise ModelError(f"no model at {target}; run `fnd train` first")
    pipeline = joblib.load(target)
    if not hasattr(pipeline, "predict_proba"):
        raise ModelError(f"artifact at {target} is not a probability-capable classifier")
    return pipeline


def file_checksum(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in constant memory."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
