"""Backward-compatible facade over `fnd.adapters.deep_keras`."""

from __future__ import annotations

from fnd.adapters.deep_keras import (
    DEEP_MODEL_PATH,
    EMBED_DIM,
    GLOVE_MEMBER,
    GLOVE_PATH,
    GLOVE_URL,
    MAX_LEN,
    OOV_TOKEN,
    build_model,
    ensure_glove,
    load_embeddings,
    train,
)

__all__ = [
    "DEEP_MODEL_PATH",
    "EMBED_DIM",
    "GLOVE_MEMBER",
    "GLOVE_PATH",
    "GLOVE_URL",
    "MAX_LEN",
    "OOV_TOKEN",
    "build_model",
    "ensure_glove",
    "load_embeddings",
    "train",
]
