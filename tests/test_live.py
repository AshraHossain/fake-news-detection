"""Live tests requiring local corpus/artifacts (excluded by default via `-m 'not live'`)."""

from __future__ import annotations

import pytest

from fnd import data, model


@pytest.mark.live
def test_live_trained_artifact_and_corpus_roundtrip() -> None:
    """Exercise the real `news.csv` corpus and saved `baseline.joblib` when explicitly requested."""
    if not data.DEFAULT_PATH.exists() or not model.DEFAULT_MODEL_PATH.exists():
        pytest.skip("live corpus/artifact not present on disk")

    frame = data.load_frame(data.DEFAULT_PATH, auto_download=False)
    split = data.make_split(frame, test_size=0.2, seed=42)
    pipeline = model.load(model.DEFAULT_MODEL_PATH)
    report = model.evaluate(pipeline, split.x_test, split.y_test)
    assert report.accuracy >= 0.90
