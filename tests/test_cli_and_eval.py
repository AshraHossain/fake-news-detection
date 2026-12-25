"""Integration tests for CLI subcommands, deterministic eval harness, and crossdomain script."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from fnd import cli, data, deep, model
from fnd import eval as fnd_eval
from scripts import crossdomain_eval
from tests.conftest import FAKE_PHRASES, REAL_PHRASES


@pytest.mark.integration
def test_cli_full_offline_lifecycle_and_subparser_flags(
    tmp_path: Path,
    synthetic_frame: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "news.csv"
    model_path = tmp_path / "baseline.joblib"
    article_path = tmp_path / "article.txt"
    synthetic_frame.to_csv(csv_path, index=False)
    article_path.write_text(FAKE_PHRASES[0] * 10, encoding="utf8")

    # 1. train with flags AFTER subcommand (previously broken in README)
    rc = cli.main(["train", "--data", str(csv_path), "--model", str(model_path), "--seed", "7"])
    assert rc == 0
    assert model_path.exists()
    assert "accuracy" in capsys.readouterr().out

    # 2. evaluate with --data AFTER subcommand AND BEFORE subcommand
    assert cli.main(["evaluate", "--data", str(csv_path), "--model", str(model_path)]) == 0
    assert "confusion matrix" in capsys.readouterr().out
    assert cli.main(["--data", str(csv_path), "--model", str(model_path), "evaluate"]) == 0
    capsys.readouterr()

    # 3. predict via --file, --text, stdin, and --mock
    assert cli.main(["predict", "--model", str(model_path), "--file", str(article_path)]) == 0
    pred_file = json.loads(capsys.readouterr().out)
    assert pred_file["label"] == "FAKE"

    assert cli.main(["predict", "--mock", "--text", REAL_PHRASES[0] * 4]) == 0
    pred_mock = json.loads(capsys.readouterr().out)
    assert pred_mock["label"] == "REAL"

    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_PHRASES[0] * 6))
    assert cli.main(["predict", "--model", str(model_path)]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "FAKE"

    # 4. explain via --mock
    assert cli.main(["explain", "--mock", "--text", FAKE_PHRASES[0] * 4]) == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["label"] == "FAKE"
    assert exp_out["pushed_fake"]

    # 5. download (already cached -> returns 0 with sha256)
    assert cli.main(["download", "--data", str(csv_path)]) == 0
    assert "sha256:" in capsys.readouterr().out

    # 6. eval subcommand (default & --mock)
    assert cli.main(["eval", "--json"]) == 0
    scorecard = json.loads(capsys.readouterr().out)
    assert scorecard["guardrail_pass_rate"] == 1.0
    assert scorecard["guardrails_total"] == 11
    assert scorecard["guardrails_passed"] == 11
    assert scorecard["accuracy"] >= 0.95
    assert cli.main(["eval", "--mock"]) == 0
    assert "Offline Evaluation Scorecard (mock)" in capsys.readouterr().out

    # 7. error handling returns exit code 1 with clean stderr
    assert cli.main(["predict", "--file", str(tmp_path / "nope.txt"), "--mock"]) == 1
    assert "error:" in capsys.readouterr().err

    monkeypatch.setattr("sys.stdin", io.StringIO("   "))
    assert cli.main(["predict", "--mock"]) == 1
    assert "nothing to classify" in capsys.readouterr().err

    # 8. --version prints package version and exits 0
    from fnd import __version__

    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--version"])
    assert exc_info.value.code == 0
    assert __version__ in capsys.readouterr().out

    # 9. FND_HOME controls dynamic CLI --data / --model defaults
    custom_home = tmp_path / "fnd-home"
    monkeypatch.setenv("FND_HOME", str(custom_home))
    parsed = cli.build_parser().parse_args(["predict", "--mock"])
    assert Path(parsed.data) == custom_home / "data" / "news.csv"
    assert Path(parsed.model) == custom_home / "artifacts" / "baseline.joblib"

    # 10. Missing [eval] extra raises actionable ModelError -> exit code 1
    import builtins

    real_import = builtins.__import__

    def _missing_eval(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "fnd.eval" or (name == "fnd" and args and args[2] and "eval" in args[2]):
            raise RuntimeError("The starlette.testclient module requires the httpx package")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _missing_eval)
    assert cli.main(["eval", "--mock"]) == 1
    assert "fake-news-detection[eval]" in capsys.readouterr().err


@pytest.mark.integration
def test_cli_deep_train_command_mocked(
    tmp_path: Path,
    synthetic_frame: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "news.csv"
    synthetic_frame.to_csv(csv_path, index=False)
    deep_out = tmp_path / "deep.keras"

    class _StubNet:
        def save(self, path: Path) -> None:
            Path(path).write_text("saved", encoding="utf8")

    monkeypatch.setattr(deep, "DEEP_MODEL_PATH", deep_out)
    monkeypatch.setattr(
        deep,
        "train",
        lambda split, epochs=50, seed=42: (_StubNet(), None, {"val_accuracy": 0.8}, None),
    )

    rc = cli.main(["deep-train", "--data", str(csv_path), "--epochs", "2"])
    assert rc == 0
    assert deep_out.exists()
    assert "val_accuracy" in capsys.readouterr().out


@pytest.mark.integration
def test_eval_runner_modes_and_cli_entry(capsys: pytest.CaptureFixture[str]) -> None:
    scorecard = fnd_eval.run_evaluation(mock_only=False)
    assert scorecard.accuracy >= 0.95
    assert scorecard.f1_fake >= 0.95
    assert scorecard.roc_auc >= 0.95
    assert scorecard.guardrail_pass_rate == 1.0
    assert scorecard.guardrails_total == 11
    assert scorecard.guardrails_passed == 11
    assert scorecard.p50_latency_ms >= 0.0
    assert scorecard.p95_latency_ms >= scorecard.p50_latency_ms

    mock_card = fnd_eval.run_evaluation(mock_only=True)
    assert mock_card.mode == "mock"
    assert mock_card.guardrail_pass_rate == 1.0

    assert fnd_eval.main([]) == 0
    out = capsys.readouterr().out
    assert "Guardrail pass" in out
    assert fnd_eval.main(["--mock", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["mode"] == "mock"

    # Failing guardrail threshold returns exit code 1
    bad_card = mock_card.model_copy(update={"guardrail_pass_rate": 0.5, "guardrails_passed": 4})
    orig_run = fnd_eval.run_evaluation
    fnd_eval.run_evaluation = lambda **kwargs: bad_card  # type: ignore[assignment]
    try:
        assert fnd_eval.main(["--mock"]) == 1
    finally:
        fnd_eval.run_evaluation = orig_run  # type: ignore[assignment]
    capsys.readouterr()


@pytest.mark.integration
def test_crossdomain_eval_script_offline(
    tmp_path: Path,
    synthetic_frame: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    liar_tsv = tmp_path / "liar_test.tsv"
    lines = [
        "1\tpants-fire\tThis shocking claim about rigged votes is completely false today.",
        "2\ttrue\tThe committee reported quarterly economic policy figures on Monday.",
        "3\tunknown-label\tShould be skipped because label is unknown.",
        "short-malformed-line",
    ]
    liar_tsv.write_text("\n".join(lines) + "\n", encoding="utf8")

    split = data.make_split(synthetic_frame, test_size=0.25, seed=7)
    pipeline, _ = model.train(split, seed=7)
    model_path = model.save(pipeline, tmp_path / "baseline.joblib")

    monkeypatch.setattr(crossdomain_eval, "LIAR_PATH", liar_tsv)
    orig_load: Any = model.load
    monkeypatch.setattr(crossdomain_eval.model, "load", lambda: orig_load(model_path))

    rc = crossdomain_eval.main()
    assert rc == 0
    output = capsys.readouterr().out
    assert "LIAR cross-domain test: 2 statements" in output
    assert "cross-domain accuracy (LIAR)" in output

    # Verify download path uses safe fetch + atomic write when file does not exist yet
    dl_liar = tmp_path / "downloaded_liar.tsv"
    monkeypatch.setattr(crossdomain_eval, "LIAR_PATH", dl_liar)
    monkeypatch.setattr(
        crossdomain_eval,
        "fetch_https_bytes",
        lambda *a, **k: ("\n".join(lines) + "\n").encode("utf8"),
    )
    stmts, lbls = crossdomain_eval.load_liar()
    assert dl_liar.exists()
    assert len(stmts) == 2
    assert lbls == ["FAKE", "REAL"]
