"""Pure deterministic validation, sanitization, URL guards, and corpus splitting."""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import urlparse

import pandas as pd
from sklearn.model_selection import train_test_split

from fnd.contracts import DataError, ModelError

REQUIRED_COLUMNS: tuple[str, ...] = ("title", "text", "label")
VALID_LABELS: frozenset[str] = frozenset({"FAKE", "REAL"})
MIN_ROWS: int = 100
MIN_CHARS: int = 20  # shorter than this carries no usable signal
MAX_CHARS: int = 200_000

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_UNTRUSTED_TAG_RE = re.compile(r"</?untrusted_context>", re.IGNORECASE)
_BLOCKED_HOSTS = frozenset({"localhost", "localhost.localdomain"})


@dataclass(frozen=True)
class Split:
    """Immutable train/test partition of the corpus."""

    x_train: pd.Series
    x_test: pd.Series
    y_train: pd.Series
    y_test: pd.Series

    def __post_init__(self) -> None:
        if len(self.x_train) == 0 or len(self.x_test) == 0:
            raise DataError("split produced an empty partition")


def sanitize_text(text: str) -> str:
    """Strip NUL and non-printable control characters while preserving tabs/newlines."""
    return _CONTROL_CHAR_RE.sub("", text).strip()


def frame_untrusted_text(text: str) -> str:
    """Sanitize untrusted text and wrap it inside passive `<untrusted_context>` boundaries."""
    sanitized = sanitize_text(text)
    neutralized = _UNTRUSTED_TAG_RE.sub("[untrusted_context]", sanitized)
    return f"<untrusted_context>\n{neutralized}\n</untrusted_context>"


def validate_documents(documents: Sequence[str]) -> list[str]:
    """Validate and sanitize a batch of documents before classification."""
    if len(documents) == 0:
        raise ModelError("no documents supplied")
    cleaned: list[str] = []
    for index, document in enumerate(documents):
        if not isinstance(document, str):
            raise ModelError(f"document {index} is {type(document).__name__}, expected str")
        stripped = sanitize_text(document)
        if len(stripped) < MIN_CHARS:
            raise ModelError(
                f"document {index} has {len(stripped)} chars; need >= {MIN_CHARS} to classify"
            )
        if len(stripped) > MAX_CHARS:
            raise ModelError(
                f"document {index} has {len(stripped)} chars; exceeds max length {MAX_CHARS}"
            )
        cleaned.append(stripped)
    return cleaned


def validate_https_url(url: str, allowed_hosts: frozenset[str] | None = None) -> str:
    """Enforce HTTPS-only outbound URLs and block local/private hosts (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise DataError(f"unsafe download URL scheme {parsed.scheme!r}; only https is allowed")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise DataError(f"unsafe download URL {url!r}: missing host")

    if hostname in _BLOCKED_HOSTS:
        raise DataError(f"unsafe download URL host {hostname!r}: local/private hosts blocked")

    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        ip = None
    if ip is not None and (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
    ):
        raise DataError(f"unsafe download URL host {hostname!r}: local/private IP blocked")

    if allowed_hosts is not None and hostname not in allowed_hosts:
        raise DataError(f"download host {hostname!r} is not in allowlist {sorted(allowed_hosts)}")

    return url


def clean_corpus_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns, normalize labels/whitespace, deduplicate, and enforce bounds."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataError(f"corpus is missing required columns: {missing}")

    clean = (
        frame.loc[:, list(REQUIRED_COLUMNS)]
        .assign(
            title=lambda f: f["title"].fillna("").astype(str).map(sanitize_text),
            text=lambda f: f["text"].fillna("").astype(str).map(sanitize_text),
            label=lambda f: f["label"].astype(str).str.strip().str.upper(),
        )
        .loc[lambda f: f["label"].isin(VALID_LABELS)]
        .loc[lambda f: (f["title"].str.len() + f["text"].str.len()) >= MIN_CHARS]
        .drop_duplicates(subset=["title", "text"])
        .reset_index(drop=True)
    )

    if len(clean) < MIN_ROWS:
        raise DataError(f"only {len(clean)} usable rows after cleaning; expected >= {MIN_ROWS}")
    if clean["label"].nunique() < 2:
        raise DataError("corpus contains a single class after cleaning")
    return clean


def to_documents(frame: pd.DataFrame) -> pd.Series:
    """Join title and body into one document per article."""
    return (frame["title"] + "\n\n" + frame["text"]).rename("document")


def make_split(frame: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Split:
    """Stratified train/test split over joined documents."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")

    documents = to_documents(frame)
    x_train, x_test, y_train, y_test = train_test_split(
        documents,
        frame["label"],
        test_size=test_size,
        random_state=seed,
        stratify=frame["label"],
    )
    return Split(x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test)
