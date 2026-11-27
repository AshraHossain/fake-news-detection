"""HTTPS-allowlisted corpus downloader and CSV loader adapter."""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from fnd.contracts import DataError
from fnd.core.validation import clean_corpus_frame, validate_https_url

DATA_URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
DEFAULT_DATA_PATH: Path = Path(__file__).resolve().parent.parent.parent / "data" / "news.csv"
ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset({"raw.githubusercontent.com"})
MIN_CORPUS_BYTES: int = 1_000_000


def download_corpus(
    path: Path = DEFAULT_DATA_PATH,
    url: str = DATA_URL,
    force: bool = False,
) -> Path:
    """Fetch the corpus to `path` over HTTPS unless already cached. Returns the path."""
    target = Path(path)
    if target.exists() and not force:
        return target

    validated_url = validate_https_url(url, allowed_hosts=ALLOWED_DOWNLOAD_HOSTS)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial")
    try:
        with urllib.request.urlopen(validated_url, timeout=60) as response:  # noqa: S310
            payload: bytes = response.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise DataError(f"could not download corpus from {validated_url}: {exc}") from exc

    if len(payload) < MIN_CORPUS_BYTES:
        raise DataError(f"downloaded corpus is implausibly small ({len(payload)} bytes)")

    tmp.write_bytes(payload)
    tmp.replace(target)
    return target


def load_frame(path: Path = DEFAULT_DATA_PATH, auto_download: bool = True) -> pd.DataFrame:
    """Load, parse, and validate the corpus into a clean DataFrame."""
    target = Path(path)
    if not target.exists():
        if not auto_download:
            raise DataError(f"corpus not found at {target}; run `fnd download` first")
        download_corpus(target)

    try:
        frame = pd.read_csv(target)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataError(f"corpus at {target} is not readable CSV: {exc}") from exc

    return clean_corpus_frame(frame)
