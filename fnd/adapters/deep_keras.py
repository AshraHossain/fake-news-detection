"""Optional GloVe + Conv1D + LSTM adapter mirroring the TensorFlow walkthrough.

Kept out of the default path: it requires TensorFlow (`uv sync --extra deep`) plus
an ~820 MB GloVe download and scores below the calibrated TF-IDF baseline on `news.csv`.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from fnd.adapters.downloader import atomic_write_bytes, fetch_https_bytes
from fnd.contracts import DataError
from fnd.core.validation import Split

GLOVE_URL = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"
ALLOWED_GLOVE_HOSTS: frozenset[str] = frozenset(
    {
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs-us-1.huggingface.co",
        "cas-bridge.xethub.hf.co",
    }
)
MAX_GLOVE_BYTES: int = 1_200_000_000
GLOVE_MEMBER = "glove.6B.50d.txt"
GLOVE_PATH: Path = Path(__file__).resolve().parent.parent.parent / "data" / GLOVE_MEMBER
DEEP_MODEL_PATH: Path = Path(__file__).resolve().parent.parent.parent / "artifacts" / "deep.keras"

EMBED_DIM: int = 50
MAX_LEN: int = 54  # walkthrough's sequence length
OOV_TOKEN: str = "<OOV>"  # noqa: S105 - Keras out-of-vocabulary placeholder token


def ensure_glove(path: Path = GLOVE_PATH, url: str = GLOVE_URL) -> Path:
    """Download and extract `glove.6B.50d.txt` over HTTPS if absent (~820 MB zip)."""
    target = Path(path)
    if target.exists():
        return target

    try:
        archive_bytes = fetch_https_bytes(
            url,
            allowed_hosts=ALLOWED_GLOVE_HOSTS,
            timeout=600.0,
            max_bytes=MAX_GLOVE_BYTES,
        )
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            payload = archive.read(GLOVE_MEMBER)
    except (DataError, zipfile.BadZipFile, KeyError) as exc:
        raise DataError(f"could not fetch GloVe archive from {url}: {exc}") from exc

    return atomic_write_bytes(target, payload)


def load_embeddings(vocabulary: dict[str, int], glove_path: Path = GLOVE_PATH) -> np.ndarray:
    """Build an embedding matrix; words absent from GloVe remain zero-initialized."""
    vectors = np.zeros((len(vocabulary) + 1, EMBED_DIM), dtype="float32")
    with open(glove_path, encoding="utf8") as handle:
        for line in handle:
            word, _, rest = line.partition(" ")
            index = vocabulary.get(word)
            if index is not None:
                vectors[index] = np.fromstring(rest, sep=" ", dtype="float32")
    return vectors


def build_model(embeddings: np.ndarray) -> Any:
    """Embedding (frozen) -> Dropout -> Conv1D -> MaxPool -> LSTM -> sigmoid."""
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import (
        LSTM,
        Conv1D,
        Dense,
        Dropout,
        Embedding,
        MaxPooling1D,
    )

    net = Sequential(
        [
            Embedding(
                embeddings.shape[0],
                EMBED_DIM,
                weights=[embeddings],
                input_length=MAX_LEN,
                trainable=False,
            ),
            Dropout(0.2),
            Conv1D(64, 5, activation="relu"),
            MaxPooling1D(pool_size=4),
            LSTM(64),
            Dense(1, activation="sigmoid"),
        ]
    )
    net.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return net


def train(
    split: Split,
    epochs: int = 50,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[Any, Any, dict[str, float], Any]:
    """Fit the deep model with EarlyStopping to prevent flat-epoch overfitting."""
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer

    tf.keras.utils.set_random_seed(seed)
    glove_path = ensure_glove(GLOVE_PATH)

    tokenizer = Tokenizer(oov_token=OOV_TOKEN)
    tokenizer.fit_on_texts(split.x_train)

    def encode(texts: Iterable[str]) -> np.ndarray:
        return np.asarray(
            pad_sequences(
                tokenizer.texts_to_sequences(texts),
                maxlen=MAX_LEN,
                padding="post",
                truncating="post",
            )
        )

    x_train, x_test = encode(split.x_train), encode(split.x_test)
    y_train = (split.y_train == "FAKE").to_numpy(dtype="float32")
    y_test = (split.y_test == "FAKE").to_numpy(dtype="float32")

    net = build_model(load_embeddings(tokenizer.word_index, glove_path=glove_path))
    history = net.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_test, y_test),
        callbacks=[EarlyStopping(patience=5, restore_best_weights=True, monitor="val_accuracy")],
        verbose=2,
    )
    loss, accuracy = net.evaluate(x_test, y_test, verbose=0)
    return net, tokenizer, {"val_loss": float(loss), "val_accuracy": float(accuracy)}, history
