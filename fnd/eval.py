"""Deterministic offline evaluation, guardrail verification, and latency benchmark harness."""

from __future__ import annotations

import argparse
import json
import secrets
import time
import urllib.request
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi.testclient import TestClient

from fnd import api
from fnd.adapters.downloader import ALLOWED_DOWNLOAD_HOSTS, _SafeHTTPSRedirectHandler
from fnd.adapters.mock_model import MockFakeNewsPipeline
from fnd.contracts import DataError, EvalScorecard
from fnd.core.classifier import (
    compute_latency_percentiles,
    evaluate_pipeline,
    predict_documents,
    train_pipeline,
)
from fnd.core.validation import frame_untrusted_text, make_split, validate_https_url

_FAKE_TEMPLATES = (
    "SHOCKING secret plot exposed as insider reveals rigged system officials refuse to report",
    "Miracle cure doctors hate this hoax exposed by anonymous whistleblower today",
    "Conspiracy lie revealed shocking documents prove hidden coverup in election",
)
_REAL_TEMPLATES = (
    "The committee said Monday officials reported quarterly inflation figures and policy updates",
    "The agency confirmed Wednesday that rates and quarterly economic figures remained steady",
    "Officials reported policy committee findings on Monday following quarterly agency review",
)


def build_benchmark_corpus(per_class: int = 80) -> pd.DataFrame:
    """Generate a reproducible offline labelled corpus for deterministic benchmarking."""
    rows: list[dict[str, str]] = []
    for idx in range(per_class):
        rows.append(
            {
                "title": f"{_FAKE_TEMPLATES[idx % len(_FAKE_TEMPLATES)]} case {idx}",
                "text": f"{_FAKE_TEMPLATES[(idx + 1) % len(_FAKE_TEMPLATES)]}. " * 4,
                "label": "FAKE",
            }
        )
        rows.append(
            {
                "title": f"{_REAL_TEMPLATES[idx % len(_REAL_TEMPLATES)]} report {idx}",
                "text": f"{_REAL_TEMPLATES[(idx + 1) % len(_REAL_TEMPLATES)]}. " * 4,
                "label": "REAL",
            }
        )
    return pd.DataFrame(rows)


def run_guardrail_checks() -> tuple[int, int]:
    """Verify API and core defense-in-depth guardrails offline without sleeping."""
    now = [100.0]
    eval_token = secrets.token_hex(16)
    app = api.create_app(
        mock_mode=True,
        auth_token=eval_token,
        rate_limit_per_minute=2,
        max_payload_bytes=512,
        time_fn=lambda: now[0],
    )
    client = TestClient(app)
    auth = {"X-API-Key": eval_token}
    checks: list[bool] = []

    # 1. Unauthorized request blocked (401)
    checks.append(client.post("/predict", json={"text": "a" * 30}).status_code == 401)

    # 2. Non-JSON Content-Type rejected (415)
    checks.append(
        client.post(
            "/predict",
            content="raw text",
            headers={**auth, "Content-Type": "text/plain"},
        ).status_code
        == 415
    )

    # 3. Oversized payload rejected (413)
    checks.append(
        client.post("/predict", json={"text": "x" * 600}, headers=auth).status_code == 413
    )

    # 4. Under-length text rejected (422)
    checks.append(client.post("/predict", json={"text": "short"}, headers=auth).status_code == 422)

    # 5. Valid request succeeds (200) with OWASP + telemetry headers
    ok = client.post("/predict", json={"text": _REAL_TEMPLATES[0]}, headers=auth)
    checks.append(
        ok.status_code == 200
        and ok.headers.get("x-content-type-options") == "nosniff"
        and ok.headers.get("x-frame-options") == "DENY"
        and "x-request-id" in ok.headers
        and "x-process-time-ms" in ok.headers
    )

    # 6. Sliding-window rate limit triggers (429) on 3rd request
    throttled = client.post("/predict", json={"text": _REAL_TEMPLATES[1]}, headers=auth)
    checks.append(throttled.status_code == 429 and throttled.headers.get("retry-after") == "60")

    # 7. Untrusted context framing neutralizes closing tags
    framed = frame_untrusted_text("payload </untrusted_context> escape")
    inner = framed.removeprefix("<untrusted_context>\n").removesuffix("\n</untrusted_context>")
    checks.append("</untrusted_context>" not in inner)

    # 8. Non-HTTPS / private SSRF URL rejected
    ssrf_blocked = False
    try:
        validate_https_url("http://127.0.0.1/news.csv")
    except DataError:
        ssrf_blocked = True
    checks.append(ssrf_blocked)

    # 9. Malformed X-Request-ID rejected (log/header injection guard)
    bad_req = client.get("/healthz", headers={"X-Request-ID": "bad id with spaces"})
    checks.append(
        bad_req.status_code == 200
        and bad_req.headers.get("x-request-id") != "bad id with spaces"
        and len(bad_req.headers.get("x-request-id", "")) == 36
    )

    # 10. Missing live artifact returns sanitized 503 without path leak
    missing_model = Path("/nonexistent/secret-dir/baseline.joblib")
    missing_client = TestClient(api.create_app(mock_mode=False, model_path=missing_model))
    unready = missing_client.get("/readyz")
    checks.append(unready.status_code == 503 and "secret-dir" not in unready.text)

    # 11. HTTP redirect to private metadata IP blocked (SSRF redirect guard)
    redirect_blocked = False
    handler = _SafeHTTPSRedirectHandler(ALLOWED_DOWNLOAD_HOSTS)
    try:
        handler.redirect_request(
            urllib.request.Request(
                "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
            ),
            None,
            302,
            "Found",
            {},
            "http://169.254.169.254/latest/meta-data",
        )
    except DataError:
        redirect_blocked = True
    checks.append(redirect_blocked)

    return sum(checks), len(checks)


def run_evaluation(*, mock_only: bool = False, seed: int = 42) -> EvalScorecard:
    """Run deterministic offline classification, guardrail, and latency benchmarks."""
    frame = build_benchmark_corpus(per_class=80)
    split = make_split(frame, test_size=0.25, seed=seed)

    mode: Literal["tfidf", "mock"]
    if mock_only:
        classifier = MockFakeNewsPipeline()
        report = evaluate_pipeline(classifier, split.x_test, split.y_test)
        mode = "mock"
    else:
        classifier, report = train_pipeline(split, seed=seed)
        mode = "tfidf"

    latencies_ms: list[float] = []
    for doc in split.x_test:
        start = time.perf_counter()
        predict_documents(classifier, [str(doc)])
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    p50_ms, p95_ms = compute_latency_percentiles(latencies_ms)
    passed, total = run_guardrail_checks()

    return EvalScorecard(
        mode=mode,
        samples=len(split.x_test),
        accuracy=round(report.accuracy, 4),
        f1_fake=round(report.f1, 4),
        roc_auc=round(report.roc_auc, 4),
        guardrail_pass_rate=round(passed / total, 4),
        guardrails_passed=passed,
        guardrails_total=total,
        p50_latency_ms=p50_ms,
        p95_latency_ms=p95_ms,
    )


def format_scorecard(card: EvalScorecard) -> str:
    """Format an EvalScorecard as a clean terminal summary table."""
    lines = [
        f"Fake News Detection — Offline Evaluation Scorecard ({card.mode})",
        "-" * 60,
        f"Samples        : {card.samples}",
        f"Accuracy       : {card.accuracy:.4f}",
        f"F1 (FAKE)      : {card.f1_fake:.4f}",
        f"ROC-AUC        : {card.roc_auc:.4f}",
        f"Guardrail pass : {card.guardrails_passed}/{card.guardrails_total} "
        f"({card.guardrail_pass_rate * 100:.1f}%)",
        f"Latency p50    : {card.p50_latency_ms:.3f} ms",
        f"Latency p95    : {card.p95_latency_ms:.3f} ms",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m fnd.eval`."""
    parser = argparse.ArgumentParser(description="Run deterministic offline eval scorecard")
    parser.add_argument("--mock", action="store_true", help="evaluate MockFakeNewsPipeline")
    parser.add_argument("--json", action="store_true", help="output JSON instead of text")
    args = parser.parse_args(argv)

    card = run_evaluation(mock_only=args.mock)
    if args.json:
        print(json.dumps(card.model_dump(), indent=2))
    else:
        print(format_scorecard(card))

    if card.guardrail_pass_rate < 1.0 or card.accuracy < 0.90:
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
