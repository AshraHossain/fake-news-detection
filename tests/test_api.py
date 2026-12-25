"""Integration tests for FastAPI endpoints, OWASP headers, auth, rate limits, and probes."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fnd import api, contracts, data, model


@pytest.mark.integration
def test_api_mock_mode_endpoints_and_owasp_headers() -> None:
    app = api.create_app(mock_mode=True)
    client = TestClient(app)

    # Web UI
    ui = client.get("/")
    assert ui.status_code == 200
    assert "text/html" in ui.headers["content-type"]
    assert ui.headers["x-content-type-options"] == "nosniff"
    assert ui.headers["x-frame-options"] == "DENY"
    assert ui.headers["referrer-policy"] == "no-referrer"
    assert ui.headers["cache-control"] == "no-store"
    assert "x-request-id" in ui.headers
    assert "x-process-time-ms" in ui.headers
    assert "default-src 'self'" in ui.headers["content-security-policy"]

    # Liveness & readiness probes
    for probe in ("/health", "/healthz", "/readyz"):
        resp = client.get(probe, headers={"X-Request-ID": "req-123"})
        assert resp.status_code == 200
        assert resp.headers["x-request-id"] == "req-123"
        body = resp.json()
        assert body["status"] == "ok"
        assert body["mode"] == "mock"
        assert body["model_loaded"] is True

    # Unsafe X-Request-ID is rejected and replaced with a generated UUID
    bad_req_id = "bad id with spaces"
    sanitized_resp = client.get("/healthz", headers={"X-Request-ID": bad_req_id})
    assert sanitized_resp.status_code == 200
    assert sanitized_resp.headers["x-request-id"] != bad_req_id
    assert len(sanitized_resp.headers["x-request-id"]) == 36

    # Predict FAKE
    pred = client.post(
        "/predict",
        json={"text": "SHOCKING: secret plot exposed that the media refuses to report today."},
    )
    assert pred.status_code == 200
    assert pred.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
    pred_body = pred.json()
    assert pred_body["label"] == "FAKE"
    assert pred_body["p_fake"] > 0.5

    # Explain REAL
    exp = client.post(
        "/explain",
        json={"text": "The committee said Monday officials reported quarterly policy figures."},
    )
    assert exp.status_code == 200
    exp_body = exp.json()
    assert exp_body["label"] == "REAL"
    assert "pushed_fake" in exp_body and "pushed_real" in exp_body


@pytest.mark.integration
def test_api_security_guardrails_401_413_415_422_429() -> None:
    now = [1_000.0]
    app = api.create_app(
        mock_mode=True,
        auth_token="super-secret-token",
        rate_limit_per_minute=2,
        max_payload_bytes=512,
        time_fn=lambda: now[0],
    )
    client = TestClient(app)

    # Probes stay open even when auth token is configured
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200

    # 401 when missing or wrong token
    assert client.post("/predict", json={"text": "a" * 30}).status_code == 401
    assert (
        client.post(
            "/predict",
            json={"text": "a" * 30},
            headers={"X-API-Key": "wrong-token"},
        ).status_code
        == 401
    )

    auth_headers = {"Authorization": "Bearer super-secret-token"}

    # 415 on non-JSON Content-Type
    bad_ct = client.post(
        "/predict",
        content="plain text payload",
        headers={**auth_headers, "Content-Type": "text/plain"},
    )
    assert bad_ct.status_code == 415

    # 413 on oversized payload
    oversized = client.post(
        "/predict",
        json={"text": "x" * 600},
        headers=auth_headers,
    )
    assert oversized.status_code == 413

    # 422 on under-length text (ModelError)
    too_short = client.post(
        "/predict",
        json={"text": "short"},
        headers={"X-API-Key": "super-secret-token"},
    )
    assert too_short.status_code == 422

    # Second allowed request (explain) -> 422 on short text uses slot 2 of rate limit
    too_short_exp = client.post(
        "/explain",
        json={"text": "tiny"},
        headers=auth_headers,
    )
    assert too_short_exp.status_code == 422

    # 429 on 3rd request within window
    throttled = client.post(
        "/predict",
        json={"text": "The committee said Monday officials reported quarterly figures."},
        headers=auth_headers,
    )
    assert throttled.status_code == 429
    assert throttled.headers["retry-after"] == "60"

    # Window advances -> allowed again
    now[0] = 1_061.0
    ok = client.post(
        "/predict",
        json={"text": "The committee said Monday officials reported quarterly figures."},
        headers=auth_headers,
    )
    assert ok.status_code == 200


@pytest.mark.integration
def test_api_live_mode_missing_and_loaded_artifact(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.joblib"
    app_missing = api.create_app(mock_mode=False, model_path=missing_path)
    client_missing = TestClient(app_missing)

    # Liveness /healthz returns 200 degraded; readiness & inference return 503 without leaking paths
    assert client_missing.get("/healthz").status_code == 200
    assert client_missing.get("/healthz").json()["model_loaded"] is False
    for route in ("/readyz", "/health"):
        probe_resp = client_missing.get(route)
        assert probe_resp.status_code == 503
        assert str(missing_path) not in probe_resp.text
    for route in ("/predict", "/explain"):
        inf_resp = client_missing.post(
            route,
            json={"text": "The committee said Monday officials reported quarterly figures."},
        )
        assert inf_resp.status_code == 503
        assert str(missing_path) not in inf_resp.text

    # Train and save a real pipeline artifact, then verify live serving
    from tests.conftest import make_synthetic_frame

    split = data.make_split(make_synthetic_frame(), test_size=0.25, seed=7)
    pipeline, _ = model.train(split, seed=7)
    artifact = model.save(pipeline, tmp_path / "trained.joblib")

    app_live = api.create_app(mock_mode=False, model_path=artifact)
    client_live = TestClient(app_live)
    assert client_live.get("/readyz").status_code == 200
    assert client_live.get("/readyz").json()["mode"] == "live"
    resp = client_live.post(
        "/predict",
        json={"text": "shocking truth exposed doctors hate this miracle secret plot"},
    )
    assert resp.status_code == 200
    assert isinstance(contracts.PredictionResult(**resp.json()), contracts.PredictionResult)


@pytest.mark.unit
def test_api_env_helpers_and_body_size_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FND_TEST_BOOL", "true")
    assert api._env_bool("FND_TEST_BOOL") is True
    monkeypatch.setenv("FND_TEST_INT", "42")
    assert api._env_int("FND_TEST_INT", 10) == 42
    monkeypatch.setenv("FND_TEST_INT", "not-an-int")
    assert api._env_int("FND_TEST_INT", 10) == 10

    # Trigger body-length check when Content-Length header is forged small
    app = api.create_app(mock_mode=True, max_payload_bytes=64)
    client = TestClient(app)
    resp = client.post(
        "/predict",
        content=('{"text":"' + "a" * 100 + '"}').encode(),
        headers={"Content-Type": "application/json", "Content-Length": "10"},
    )
    assert resp.status_code == 413
    assert 'Is it <span class="em">fake</span>?' in api._load_ui_html()
