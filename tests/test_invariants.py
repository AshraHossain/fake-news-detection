"""Architectural layering and immutability invariant tests (AST-enforced)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
FND_ROOT = REPO_ROOT / "fnd"

FORBIDDEN_CORE_IMPORTS = frozenset(
    {
        "fastapi",
        "starlette",
        "uvicorn",
        "urllib.request",
        "urllib.error",
        "joblib",
        "tensorflow",
        "httpx",
        "httpx2",
    }
)


def _iter_imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf8"), filename=str(py_file))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
            modules.add(node.module.split(".")[0])
    return modules


def _uses_os_environ(py_file: Path) -> bool:
    tree = ast.parse(py_file.read_text(encoding="utf8"), filename=str(py_file))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in {"environ", "getenv"}
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
        ):
            return True
    return False


@pytest.mark.unit
def test_contracts_and_core_never_import_framework_or_io_modules() -> None:
    targets = [FND_ROOT / "contracts.py", *sorted((FND_ROOT / "core").glob("*.py"))]
    assert len(targets) >= 4
    for path in targets:
        imported = _iter_imported_modules(path)
        violations = imported & FORBIDDEN_CORE_IMPORTS
        assert not violations, f"{path.relative_to(REPO_ROOT)} imported forbidden: {violations}"
        assert not _uses_os_environ(path), f"{path.relative_to(REPO_ROOT)} reads os.environ"


@pytest.mark.unit
def test_all_contract_models_are_frozen() -> None:
    from fnd import contracts

    model_classes = [
        obj
        for obj in vars(contracts).values()
        if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel
    ]
    assert len(model_classes) >= 5
    for cls in model_classes:
        assert cls.model_config.get("frozen") is True, f"{cls.__name__} must be frozen"


@pytest.mark.unit
def test_web_ui_does_not_use_innerhtml_interpolation() -> None:
    html = (FND_ROOT / "static" / "index.html").read_text(encoding="utf8")
    assert ".innerHTML" not in html, "index.html must use safe DOM nodes, not innerHTML"
