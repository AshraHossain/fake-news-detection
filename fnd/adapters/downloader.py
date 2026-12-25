"""HTTPS-allowlisted corpus downloader and CSV loader adapter."""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from fnd.adapters.paths import default_data_path
from fnd.contracts import DataError
from fnd.core.validation import clean_corpus_frame, validate_https_url

DATA_URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
DEFAULT_DATA_PATH: Path = default_data_path()
ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset({"raw.githubusercontent.com"})
MIN_CORPUS_BYTES: int = 1_000_000
MAX_CORPUS_BYTES: int = 100_000_000
DEFAULT_MAX_RETRIES: int = 3
_CHUNK_BYTES: int = 65_536


class _SafeHTTPSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every HTTP redirect target against HTTPS + host allowlists."""

    def __init__(self, allowed_hosts: frozenset[str] | None) -> None:
        self._allowed_hosts = allowed_hosts

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_https_url(newurl, allowed_hosts=self._allowed_hosts)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _read_bounded(response: Any, max_bytes: int) -> bytes:
    """Read an HTTP response stream in chunks while enforcing a hard byte cap."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk: bytes = response.read(min(_CHUNK_BYTES, max_bytes - total + 1))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise DataError(f"downloaded payload exceeds max size of {max_bytes} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def fetch_https_bytes(
    url: str,
    *,
    allowed_hosts: frozenset[str] | None = None,
    timeout: float = 60.0,
    max_bytes: int = MAX_CORPUS_BYTES,
    max_retries: int = DEFAULT_MAX_RETRIES,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bytes:
    """Fetch bytes over HTTPS with SSRF redirect checks, size cap, and bounded retries."""
    if max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
    if max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries}")

    validated_url = validate_https_url(url, allowed_hosts=allowed_hosts)
    opener = urllib.request.build_opener(_SafeHTTPSRedirectHandler(allowed_hosts))
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            with opener.open(validated_url, timeout=timeout) as response:
                return _read_bounded(response, max_bytes)
        except (urllib.error.URLError, TimeoutError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                sleep_fn(0.5 * (2**attempt))

    raise DataError(
        f"could not download from {validated_url} after {max_retries} attempt(s): {last_exc}"
    ) from last_exc


def atomic_write_bytes(target: Path, payload: bytes) -> Path:
    """Write bytes atomically via a `.partial` temp file and clean up on failure."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".partial")
    try:
        tmp.write_bytes(payload)
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def download_corpus(
    path: Path = DEFAULT_DATA_PATH,
    url: str = DATA_URL,
    force: bool = False,
) -> Path:
    """Fetch the corpus to `path` over HTTPS unless already cached. Returns the path."""
    target = Path(path)
    if target.exists() and not force:
        return target

    payload = fetch_https_bytes(
        url,
        allowed_hosts=ALLOWED_DOWNLOAD_HOSTS,
        timeout=60.0,
        max_bytes=MAX_CORPUS_BYTES,
    )
    if len(payload) < MIN_CORPUS_BYTES:
        raise DataError(f"downloaded corpus is implausibly small ({len(payload)} bytes)")

    return atomic_write_bytes(target, payload)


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
