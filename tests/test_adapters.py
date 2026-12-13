"""Unit & integration tests for isolated I/O adapters (storage, downloader, mock, deep_keras)."""

from __future__ import annotations

import io
import sys
import types
import urllib.error
import zipfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from fnd import contracts, data, deep, model
from fnd.adapters import deep_keras, downloader, mock_model, storage
from tests.conftest import FAKE_PHRASES, REAL_PHRASES


@pytest.mark.unit
def test_storage_save_load_checksum_and_errors(
    tmp_path: Path, synthetic_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    split = data.make_split(synthetic_frame, test_size=0.25, seed=7)
    pipeline, _ = model.train(split, seed=7)

    model_path = tmp_path / "nested" / "baseline.joblib"
    saved = storage.save_pipeline(pipeline, model_path)
    assert saved == model_path
    assert len(storage.file_checksum(model_path)) == 64

    reloaded = storage.load_pipeline(model_path)
    preds = model.predict(reloaded, [FAKE_PHRASES[0] * 10, REAL_PHRASES[0] * 10])
    assert preds[0].label == "FAKE"
    assert preds[1].label == "REAL"

    with pytest.raises(contracts.ModelError, match="train"):
        storage.load_pipeline(tmp_path / "missing.joblib")

    bad_artifact = tmp_path / "bad.joblib"
    joblib.dump({"not": "a classifier"}, bad_artifact)
    with pytest.raises(contracts.ModelError, match="probability-capable"):
        storage.load_pipeline(bad_artifact)

    # Failed atomic write cleans up .partial file
    failed_path = tmp_path / "failed.joblib"

    def _fail_dump(obj: object, target: Path, compress: int = 3) -> None:
        Path(target).write_bytes(b"corrupt")
        raise OSError("disk full")

    monkeypatch.setattr(storage.joblib, "dump", _fail_dump)
    with pytest.raises(OSError, match="disk full"):
        storage.save_pipeline(pipeline, failed_path)
    assert not failed_path.exists()
    assert not failed_path.with_suffix(".joblib.partial").exists()


@pytest.mark.unit
def test_downloader_load_frame_and_mocked_network(
    tmp_path: Path, synthetic_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    csv_path = tmp_path / "news.csv"
    synthetic_frame.to_csv(csv_path, index=False)

    loaded = downloader.load_frame(csv_path, auto_download=False)
    assert len(loaded) == len(synthetic_frame)
    assert downloader.download_corpus(csv_path, force=False) == csv_path

    # Unreadable CSV
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_bytes(b"\xff\xfe\x00\x00")
    with pytest.raises(contracts.DataError, match="not readable CSV"):
        downloader.load_frame(bad_csv, auto_download=False)

    # Missing file without auto-download
    with pytest.raises(contracts.DataError, match="corpus not found"):
        downloader.load_frame(tmp_path / "absent.csv", auto_download=False)

    # Mocked successful HTTPS download (>1MB)
    big_csv = synthetic_frame.to_csv(index=False).encode("utf8")
    padded = big_csv + b"\n" * (1_050_000 - len(big_csv))

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *a, **k: _FakeResp(padded))
    dl_path = tmp_path / "dl" / "news.csv"
    result_path = downloader.download_corpus(dl_path, force=True)
    assert result_path.exists()
    assert len(data.load_frame(dl_path, auto_download=False)) == len(synthetic_frame)

    # Auto-download when file does not exist yet
    auto_path = tmp_path / "auto" / "news.csv"
    assert len(downloader.load_frame(auto_path, auto_download=True)) == len(synthetic_frame)

    # Implausibly small download rejected
    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *a, **k: _FakeResp(b"tiny"))
    with pytest.raises(contracts.DataError, match="implausibly small"):
        downloader.download_corpus(tmp_path / "small.csv", force=True)

    # Network failure wrapped in DataError
    def _boom(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(downloader.urllib.request, "urlopen", _boom)
    with pytest.raises(contracts.DataError, match="could not download"):
        downloader.download_corpus(tmp_path / "fail.csv", force=True)


@pytest.mark.unit
def test_mock_fake_news_pipeline_predict_and_explain() -> None:
    pipe = mock_model.MockFakeNewsPipeline()
    preds = model.predict(
        pipe,
        [
            "SHOCKING: secret plot exposed that rigged the election and media refuses to report.",
            "The committee said Monday officials reported quarterly inflation figures and policy.",
        ],
    )
    assert preds[0].label == "FAKE"
    assert preds[0].p_fake > 0.7
    assert preds[1].label == "REAL"
    assert preds[1].p_fake < 0.3

    labels = pipe.predict(["SHOCKING SECRET CONSPIRACY REVEALED TO EVERYONE TODAY!!"])
    assert list(labels) == ["FAKE"]

    explanation = model.explain(
        pipe,
        "SHOCKING secret plot revealed while the committee reported figures Monday.",
        top_k=5,
    )
    assert explanation.pushed_fake
    assert explanation.pushed_real
    assert all(t.weight > 0 for t in explanation.pushed_fake)
    assert all(t.weight < 0 for t in explanation.pushed_real)


@pytest.mark.unit
def test_deep_keras_adapter_offline_with_mocked_tensorflow(
    tmp_path: Path, synthetic_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Test ensure_glove caching & mocked zip extraction
    glove_file = tmp_path / "glove.6B.50d.txt"
    vec = " ".join(["0.1"] * deep.EMBED_DIM)
    glove_content = f"shocking {vec}\ncommittee {vec}\n".encode()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(deep.GLOVE_MEMBER, glove_content)
    zip_bytes = buf.getvalue()

    class _FakeResp:
        def read(self) -> bytes:
            return zip_bytes

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(deep_keras.urllib.request, "urlopen", lambda *a, **k: _FakeResp())
    extracted = deep.ensure_glove(glove_file)
    assert extracted == glove_file
    assert glove_file.exists()
    # Second call uses cache
    assert deep.ensure_glove(glove_file) == glove_file

    # Corrupt zip / network failure raises DataError
    def _bad_glove(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(deep_keras.urllib.request, "urlopen", _bad_glove)
    with pytest.raises(contracts.DataError, match="could not fetch GloVe"):
        deep.ensure_glove(tmp_path / "missing_glove.txt")

    # Test load_embeddings
    emb = deep.load_embeddings({"shocking": 1, "unknownword": 2}, glove_path=glove_file)
    assert emb.shape == (3, deep.EMBED_DIM)
    assert np.allclose(emb[1], 0.1)
    assert np.allclose(emb[2], 0.0)

    # Mock minimal tensorflow.keras modules to cover build_model() and train() offline
    class _DummyModel:
        def __init__(self, layers: list[Any]) -> None:
            self.layers = layers
            self.compiled = False

        def compile(self, **kwargs: Any) -> None:
            self.compiled = True

        def fit(self, *args: Any, **kwargs: Any) -> dict[str, list[float]]:
            return {"val_accuracy": [0.85]}

        def evaluate(self, *args: Any, **kwargs: Any) -> tuple[float, float]:
            return (0.35, 0.85)

        def save(self, path: Path) -> None:
            Path(path).write_text("keras-stub", encoding="utf8")

    class _DummyTokenizer:
        def __init__(self, oov_token: str = deep.OOV_TOKEN) -> None:
            self.oov_token = oov_token
            self.word_index: dict[str, int] = {}

        def fit_on_texts(self, texts: Any) -> None:
            self.word_index = {"shocking": 1, "committee": 2}

        def texts_to_sequences(self, texts: Any) -> list[list[int]]:
            return [[1, 2] for _ in texts]

    tf_mod = types.ModuleType("tensorflow")
    keras_mod = types.ModuleType("tensorflow.keras")
    layers_mod = types.ModuleType("tensorflow.keras.layers")
    callbacks_mod = types.ModuleType("tensorflow.keras.callbacks")
    prep_mod = types.ModuleType("tensorflow.keras.preprocessing")
    seq_mod = types.ModuleType("tensorflow.keras.preprocessing.sequence")
    text_mod = types.ModuleType("tensorflow.keras.preprocessing.text")
    utils_mod = types.ModuleType("tensorflow.keras.utils")

    utils_mod.set_random_seed = lambda seed: None  # type: ignore[attr-defined]
    keras_mod.Sequential = _DummyModel  # type: ignore[attr-defined]
    keras_mod.utils = utils_mod  # type: ignore[attr-defined]
    tf_mod.keras = keras_mod  # type: ignore[attr-defined]

    for layer_name in ("Embedding", "Dropout", "Conv1D", "MaxPooling1D", "LSTM", "Dense"):
        setattr(layers_mod, layer_name, lambda *a, _n=layer_name, **k: (_n, a, k))
    callbacks_mod.EarlyStopping = lambda **k: ("EarlyStopping", k)  # type: ignore[attr-defined]
    seq_mod.pad_sequences = lambda seqs, **k: np.zeros((len(seqs), deep.MAX_LEN), dtype="int32")  # type: ignore[attr-defined]
    text_mod.Tokenizer = _DummyTokenizer  # type: ignore[attr-defined]

    for name, mod in (
        ("tensorflow", tf_mod),
        ("tensorflow.keras", keras_mod),
        ("tensorflow.keras.layers", layers_mod),
        ("tensorflow.keras.callbacks", callbacks_mod),
        ("tensorflow.keras.preprocessing", prep_mod),
        ("tensorflow.keras.preprocessing.sequence", seq_mod),
        ("tensorflow.keras.preprocessing.text", text_mod),
        ("tensorflow.keras.utils", utils_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setattr(deep_keras, "GLOVE_PATH", glove_file)
    split = data.make_split(synthetic_frame, test_size=0.25, seed=7)
    net, tok, metrics, history = deep.train(split, epochs=2, batch_size=16, seed=7)
    assert net.compiled is True
    assert tok.word_index["shocking"] == 1
    assert metrics == {"val_loss": 0.35, "val_accuracy": 0.85}
    assert "val_accuracy" in history
