"""Backward-compatible facade over `fnd.core.validation` and `fnd.adapters.downloader`."""

from __future__ import annotations

from pathlib import Path

from fnd.adapters.downloader import DATA_URL, DEFAULT_DATA_PATH, download_corpus, load_frame
from fnd.adapters.storage import file_checksum
from fnd.contracts import DataError
from fnd.core.validation import (
    MIN_CHARS,
    MIN_ROWS,
    REQUIRED_COLUMNS,
    VALID_LABELS,
    Split,
    clean_corpus_frame,
    make_split,
    to_documents,
)

DEFAULT_PATH: Path = DEFAULT_DATA_PATH
download = download_corpus


def checksum(path: Path = DEFAULT_PATH) -> str:
    """SHA-256 of the corpus file, for reproducibility notes."""
    return file_checksum(path)


__all__ = [
    "DATA_URL",
    "DEFAULT_PATH",
    "MIN_CHARS",
    "MIN_ROWS",
    "REQUIRED_COLUMNS",
    "VALID_LABELS",
    "DataError",
    "Split",
    "checksum",
    "clean_corpus_frame",
    "download",
    "load_frame",
    "make_split",
    "to_documents",
]
