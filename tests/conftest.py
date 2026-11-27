"""Shared deterministic offline fixtures for fake-news-detection tests."""

from __future__ import annotations

import pandas as pd
import pytest

FAKE_PHRASES = (
    "shocking truth exposed",
    "doctors hate this miracle",
    "secret plot revealed today",
)
REAL_PHRASES = (
    "the committee said monday",
    "officials reported quarterly figures",
    "the agency confirmed policy",
)


def make_synthetic_frame(per_class: int = 60) -> pd.DataFrame:
    """Build a deterministic separable FAKE/REAL DataFrame for offline tests."""
    rows: list[dict[str, str]] = []
    for index in range(per_class):
        rows.append(
            {
                "title": f"{FAKE_PHRASES[index % 3]} number {index}",
                "text": f"{FAKE_PHRASES[(index + 1) % 3]} " * 12,
                "label": "FAKE",
            }
        )
        rows.append(
            {
                "title": f"{REAL_PHRASES[index % 3]} report {index}",
                "text": f"{REAL_PHRASES[(index + 1) % 3]} " * 12,
                "label": "REAL",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_frame() -> pd.DataFrame:
    """Return a fresh copy of the deterministic synthetic corpus."""
    return make_synthetic_frame()
