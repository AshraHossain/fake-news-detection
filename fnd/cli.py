"""Command line entry point: download, train, evaluate, predict, explain, eval, deep-train."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from fnd import __version__, data, model
from fnd.adapters.mock_model import MockFakeNewsPipeline
from fnd.adapters.paths import default_data_path, default_model_path


def _use_mock(args: argparse.Namespace) -> bool:
    if getattr(args, "mock", False):
        return True
    return os.environ.get("FND_MOCK", "").strip().lower() in {"1", "true", "yes", "on"}


def _load_classifier(args: argparse.Namespace) -> Any:
    if _use_mock(args):
        return MockFakeNewsPipeline()
    return model.load(Path(args.model))


def _read_documents(args: argparse.Namespace) -> list[str]:
    if args.file:
        path = Path(args.file)
        if not path.exists():
            raise model.ModelError(f"no such file: {path}")
        return [path.read_text(encoding="utf8", errors="replace")]
    if args.text:
        return [args.text]
    piped = sys.stdin.read()
    if not piped.strip():
        raise model.ModelError("nothing to classify: pass --text, --file, or pipe stdin")
    return [piped]


def cmd_download(args: argparse.Namespace) -> int:
    path = data.download(Path(args.data), force=args.force)
    print(f"corpus: {path}\nsha256: {data.checksum(path)}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    frame = data.load_frame(Path(args.data))
    split = data.make_split(frame, test_size=args.test_size, seed=args.seed)
    print(f"corpus: {len(frame)} rows | train {len(split.x_train)} | test {len(split.x_test)}")

    pipeline, report = model.train(split, seed=args.seed, cross_validate=args.cross_validate)
    path = model.save(pipeline, Path(args.model))
    print(report.summary())
    print(f"\nsaved: {path}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    frame = data.load_frame(Path(args.data))
    split = data.make_split(frame, test_size=args.test_size, seed=args.seed)
    report = model.evaluate(_load_classifier(args), split.x_test, split.y_test)
    print(report.summary())
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    results = [
        item.model_dump() for item in model.predict(_load_classifier(args), _read_documents(args))
    ]
    print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    document = _read_documents(args)[0]
    explanation = model.explain(_load_classifier(args), document)
    print(json.dumps(explanation.model_dump(), indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    try:
        from fnd import eval as fnd_eval
    except (ImportError, RuntimeError) as exc:
        raise model.ModelError(
            "fnd eval requires the 'eval' extra: pip install 'fake-news-detection[eval]'"
        ) from exc

    eval_argv: list[str] = []
    if _use_mock(args):
        eval_argv.append("--mock")
    if args.json:
        eval_argv.append("--json")
    return fnd_eval.main(eval_argv)


def cmd_deep_train(args: argparse.Namespace) -> int:
    from fnd import deep

    frame = data.load_frame(Path(args.data))
    split = data.make_split(frame, test_size=args.test_size, seed=args.seed)
    net, _tokenizer, metrics, _history = deep.train(split, epochs=args.epochs, seed=args.seed)
    deep.DEEP_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    net.save(deep.DEEP_MODEL_PATH)
    print(json.dumps(metrics, indent=2))
    print(f"saved: {deep.DEEP_MODEL_PATH}")
    return 0


def _shared_options_parser() -> argparse.ArgumentParser:
    """Shared flags accepted both before and after subcommands."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", default=argparse.SUPPRESS, help="corpus CSV path")
    common.add_argument("--model", default=argparse.SUPPRESS, help="model artifact path")
    common.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    common.add_argument("--test-size", type=float, default=argparse.SUPPRESS)
    common.add_argument("--mock", action="store_true", default=argparse.SUPPRESS)
    return common


def build_parser() -> argparse.ArgumentParser:
    """Build the `fnd` CLI parser accepting global flags before or after subcommands."""
    parser = argparse.ArgumentParser(prog="fnd", description="Fake news detection")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--data", default=str(default_data_path()), help="corpus CSV path")
    parser.add_argument("--model", default=str(default_model_path()), help="model artifact")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--mock", action="store_true", help="use deterministic offline mock model")

    common = _shared_options_parser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", parents=[common], help="fetch the corpus")
    download.add_argument("--force", action="store_true")
    download.set_defaults(func=cmd_download)

    train = subparsers.add_parser("train", parents=[common], help="train the TF-IDF baseline")
    train.add_argument("--cross-validate", action="store_true", help="add 5-fold CV on train")
    train.set_defaults(func=cmd_train)

    subparsers.add_parser("evaluate", parents=[common], help="score a saved model").set_defaults(
        func=cmd_evaluate
    )

    predict = subparsers.add_parser("predict", parents=[common], help="classify an article")
    predict.add_argument("--text")
    predict.add_argument("--file")
    predict.set_defaults(func=cmd_predict)

    explain = subparsers.add_parser(
        "explain", parents=[common], help="classify and show which words drove it"
    )
    explain.add_argument("--text")
    explain.add_argument("--file")
    explain.set_defaults(func=cmd_explain)

    eval_cmd = subparsers.add_parser(
        "eval", parents=[common], help="run deterministic offline benchmark & guardrail scorecard"
    )
    eval_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    eval_cmd.set_defaults(func=cmd_eval)

    deep_train = subparsers.add_parser(
        "deep-train", parents=[common], help="train the GloVe+CNN+LSTM model"
    )
    deep_train.add_argument("--epochs", type=int, default=50)
    deep_train.set_defaults(func=cmd_deep_train)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (data.DataError, model.ModelError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
