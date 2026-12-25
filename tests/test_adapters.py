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
            self._stream = io.BytesIO(payload)

        def read(self, size: int = -1) -> bytes:
            return self._stream.read(size)

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    class _FakeOpener:
        def __init__(self, fn: Any) -> None:
            self._fn = fn

        def open(self, url: str, timeout: float = 60.0) -> Any:
            return self._fn(url, timeout=timeout)

    monkeypatch.setattr(
        downloader.urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(lambda *a, **k: _FakeResp(padded)),
    )
    dl_path = tmp_path / "dl" / "news.csv"
    result_path = downloader.download_corpus(dl_path, force=True)
    assert result_path.exists()
    assert len(data.load_frame(dl_path, auto_download=False)) == len(synthetic_frame)

    # Auto-download when file does not exist yet
    auto_path = tmp_path / "auto" / "news.csv"
    assert len(downloader.load_frame(auto_path, auto_download=True)) == len(synthetic_frame)

    # Implausibly small download rejected
    monkeypatch.setattr(
        downloader.urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(lambda *a, **k: _FakeResp(b"tiny")),
    )
    with pytest.raises(contracts.DataError, match="implausibly small"):
        downloader.download_corpus(tmp_path / "small.csv", force=True)

    # Bounded retries with backoff: transient failure then success
    attempts = {"n": 0}
    sleeps: list[float] = []

    def _flaky(url: str, timeout: float = 60.0) -> _FakeResp:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("transient")
        return _FakeResp(b"ok-bytes")

    monkeypatch.setattr(
        downloader.urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(_flaky),
    )
    fetched = downloader.fetch_https_bytes(
        downloader.DATA_URL,
        allowed_hosts=downloader.ALLOWED_DOWNLOAD_HOSTS,
        max_bytes=1024,
        max_retries=3,
        sleep_fn=sleeps.append,
    )
    assert fetched == b"ok-bytes"
    assert attempts["n"] == 2
    assert sleeps == [0.5]

    # Kill switch after 3 failed retries raises DataError
    retry_sleeps: list[float] = []

    def _boom(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(
        downloader.urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(_boom),
    )
    with pytest.raises(contracts.DataError, match="after 3 attempt"):
        downloader.fetch_https_bytes(
            downloader.DATA_URL,
            allowed_hosts=downloader.ALLOWED_DOWNLOAD_HOSTS,
            max_retries=3,
            sleep_fn=retry_sleeps.append,
        )
    assert retry_sleeps == [0.5, 1.0]

    # Oversized response exceeds max_bytes without retrying
    oversize_calls = {"n": 0}

    def _huge(*args: object, **kwargs: object) -> _FakeResp:
        oversize_calls["n"] += 1
        return _FakeResp(b"x" * 200)

    monkeypatch.setattr(
        downloader.urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(_huge),
    )
    with pytest.raises(contracts.DataError, match="exceeds max size"):
        downloader.fetch_https_bytes(
            downloader.DATA_URL,
            allowed_hosts=downloader.ALLOWED_DOWNLOAD_HOSTS,
            max_bytes=64,
            sleep_fn=lambda _: None,
        )
    assert oversize_calls["n"] == 1

    # Invalid fetch bounds rejected
    with pytest.raises(ValueError, match="max_bytes"):
        downloader.fetch_https_bytes(downloader.DATA_URL, max_bytes=0)
    with pytest.raises(ValueError, match="max_retries"):
        downloader.fetch_https_bytes(downloader.DATA_URL, max_retries=0)

    # Redirect handler re-validates every hop against HTTPS + host allowlist
    import urllib.request as urllib_req

    handler = downloader._SafeHTTPSRedirectHandler(downloader.ALLOWED_DOWNLOAD_HOSTS)
    req = urllib_req.Request(
        "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
    )
    for bad_target in (
        "http://raw.githubusercontent.com/file.csv",
        "https://169.254.169.254/latest/meta-data",
        "https://evil.example.com/steal.csv",
    ):
        with pytest.raises(contracts.DataError):
            handler.redirect_request(req, None, 302, "Found", {}, bad_target)  # type: ignore[arg-type]

    ok_redirect = handler.redirect_request(
        req,
        None,  # type: ignore[arg-type]
        302,
        "Found",
        {},  # type: ignore[arg-type]
        "https://raw.githubusercontent.com/lutzhamel/fake-news/main/data/fake_or_real_news.csv",
    )
    assert ok_redirect is not None
    assert ok_redirect.full_url.startswith("https://raw.githubusercontent.com/")

    # atomic_write_bytes cleans up .partial file on write/replace error
    failed_target = tmp_path / "atomic_fail.bin"
    orig_replace = Path.replace

    def _fail_replace(self: Path, target: Path) -> Path:
        if self.name.endswith(".partial"):
            raise OSError("rename failed")
        return orig_replace(self, target)

    monkeypatch.setattr(Path, "replace", _fail_replace)
    with pytest.raises(OSError, match="rename failed"):
        downloader.atomic_write_bytes(failed_target, b"data")
    assert not failed_target.exists()
    assert not failed_target.with_suffix(".bin.partial").exists()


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

    monkeypatch.setattr(deep_keras, "fetch_https_bytes", lambda *a, **k: zip_bytes)
    extracted = deep.ensure_glove(glove_file)
    assert extracted == glove_file
    assert glove_file.exists()
    # Second call uses cache
    assert deep.ensure_glove(glove_file) == glove_file

    # Corrupt zip / network failure raises DataError
    def _bad_glove(*args: object, **kwargs: object) -> bytes:
        raise contracts.DataError("offline")

    monkeypatch.setattr(deep_keras, "fetch_https_bytes", _bad_glove)
    with pytest.raises(contracts.DataError, match="could not fetch GloVe"):
        deep.ensure_glove(tmp_path / "missing_glove.txt")

    monkeypatch.setattr(deep_keras, "fetch_https_bytes", lambda *a, **k: b"not-a-zip")
    with pytest.raises(contracts.DataError, match="could not fetch GloVe"):
        deep.ensure_glove(tmp_path / "corrupt_glove.txt")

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


@pytest.mark.unit
def test_resolve_state_dir_for_env_checkout_and_wheel_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fnd.adapters import paths

    # 1. Explicit FND_HOME overrides everything
    custom_home = tmp_path / "custom-home"
    monkeypatch.setenv("FND_HOME", str(custom_home))
    assert paths.resolve_state_dir() == custom_home
    assert paths.default_data_path() == custom_home / "data" / "news.csv"
    assert paths.default_model_path() == custom_home / "artifacts" / "baseline.joblib"
    assert paths.default_glove_path() == custom_home / "data" / "glove.6B.50d.txt"
    assert paths.default_deep_model_path() == custom_home / "artifacts" / "deep.keras"

    # 2. Source checkout / app root with pyproject.toml or artifacts/ resolves in-place
    monkeypatch.delenv("FND_HOME", raising=False)
    checkout_root = tmp_path / "checkout"
    checkout_root.mkdir()
    (checkout_root / "pyproject.toml").write_text("[project]\nname='fnd'\n", encoding="utf8")
    assert paths.resolve_state_dir(checkout_root) == checkout_root

    # 3. Wheel install in site-packages uses XDG_DATA_HOME when set
    fake_site_packages = tmp_path / "site-packages"
    fake_site_packages.mkdir()
    xdg_dir = tmp_path / "xdg-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg_dir))
    assert paths.resolve_state_dir(fake_site_packages) == xdg_dir / "fnd"

    # 4. Wheel install falls back to ~/.local/share/fnd when XDG_DATA_HOME is unset
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert paths.resolve_state_dir(fake_site_packages) == Path.home() / ".local" / "share" / "fnd"
