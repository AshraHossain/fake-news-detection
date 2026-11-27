"""Deterministic offline mock classifier (`FND_MOCK=1`) requiring zero trained artifacts."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from types import MappingProxyType

import numpy as np

_TOKEN_RE = re.compile(r"[a-z]+")

_LEXICON: MappingProxyType[str, float] = MappingProxyType(
    {
        # Stylistic sensationalist / clickbait tokens -> positive (FAKE)
        "shocking": 0.95,
        "exposed": 0.85,
        "secret": 0.80,
        "plot": 0.75,
        "rigged": 0.90,
        "refuses": 0.70,
        "miracle": 0.85,
        "conspiracy": 0.95,
        "lie": 0.80,
        "hoax": 0.90,
        "hate": 0.65,
        "revealed": 0.70,
        "doctors": 0.55,
        "truth": 0.45,
        # Wire-service / institutional reporting tokens -> negative (REAL)
        "committee": -0.85,
        "officials": -0.80,
        "reported": -0.75,
        "agency": -0.80,
        "confirmed": -0.75,
        "quarterly": -0.85,
        "figures": -0.70,
        "monday": -0.55,
        "wednesday": -0.55,
        "policy": -0.70,
        "inflation": -0.75,
        "rates": -0.60,
        "said": -0.45,
    }
)


class MockFakeNewsPipeline:
    """Deterministic zero-artifact lexical classifier for offline demos, CI, and tests."""

    classes_: np.ndarray = np.array(["FAKE", "REAL"])

    def _score_document(self, document: str) -> float:
        tokens = _TOKEN_RE.findall(document.lower())
        margin = sum(_LEXICON.get(tok, 0.0) for tok in tokens)
        if document.isupper() or "!!" in document:
            margin += 0.5
        return 1.0 / (1.0 + math.exp(-margin))

    def predict_proba(self, documents: Sequence[str]) -> np.ndarray:
        """Return calibrated-like probabilities shaped `(n_samples, 2)` for `[FAKE, REAL]`."""
        rows = []
        for doc in documents:
            p_fake = self._score_document(doc)
            rows.append([p_fake, 1.0 - p_fake])
        return np.asarray(rows, dtype=float)

    def predict(self, documents: Sequence[str]) -> np.ndarray:
        """Return predicted class labels (`FAKE` or `REAL`)."""
        probs = self.predict_proba(documents)[:, 0]
        return np.asarray(["FAKE" if p >= 0.5 else "REAL" for p in probs])

    def explain_terms(self, document: str) -> list[tuple[str, float]]:
        """Return deduplicated lexical contributions matching `explain_document` sign rules."""
        counts: dict[str, int] = {}
        for tok in _TOKEN_RE.findall(document.lower()):
            if tok in _LEXICON:
                counts[tok] = counts.get(tok, 0) + 1
        return [
            (tok, round(_LEXICON[tok] * (1.0 + math.log(count)), 4))
            for tok, count in counts.items()
        ]
