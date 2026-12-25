"""Wheel-safe default data and model artifact path resolution."""

from __future__ import annotations

import os
from pathlib import Path

_PACKAGE_PARENT: Path = Path(__file__).resolve().parent.parent.parent


def resolve_state_dir(package_parent: Path = _PACKAGE_PARENT) -> Path:
    """Resolve base directory for `data/` and `artifacts/`.

    Precedence:
    1. Explicit `FND_HOME` environment variable.
    2. Editable source checkout / container app root containing `pyproject.toml`,
       `artifacts/`, or `data/`.
    3. XDG user data directory (`$XDG_DATA_HOME/fnd` or `~/.local/share/fnd`)
       so non-editable wheel installs never write into `site-packages/`.
    """
    env_home = os.environ.get("FND_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()

    if (
        (package_parent / "pyproject.toml").is_file()
        or (package_parent / "artifacts").is_dir()
        or (package_parent / "data").is_dir()
    ):
        return package_parent

    xdg_home = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_home).expanduser() if xdg_home else Path.home() / ".local" / "share"
    return base / "fnd"


def default_data_path() -> Path:
    """Return the default corpus CSV path."""
    return resolve_state_dir() / "data" / "news.csv"


def default_model_path() -> Path:
    """Return the default trained baseline pipeline path."""
    return resolve_state_dir() / "artifacts" / "baseline.joblib"


def default_glove_path() -> Path:
    """Return the default GloVe embedding file path."""
    return resolve_state_dir() / "data" / "glove.6B.50d.txt"


def default_deep_model_path() -> Path:
    """Return the default optional Keras model path."""
    return resolve_state_dir() / "artifacts" / "deep.keras"
