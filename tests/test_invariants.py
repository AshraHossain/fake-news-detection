"""Architectural layering and immutability invariant tests (AST-enforced)."""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
FND_ROOT = REPO_ROOT / "fnd"

FORBIDDEN_ADAPTER_IMPORTS = frozenset({"fastapi", "starlette", "uvicorn"})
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
def test_adapters_never_import_web_framework_modules() -> None:
    adapters = sorted((FND_ROOT / "adapters").glob("*.py"))
    assert len(adapters) >= 4
    for path in adapters:
        violations = _iter_imported_modules(path) & FORBIDDEN_ADAPTER_IMPORTS
        assert not violations, f"{path.relative_to(REPO_ROOT)} imported forbidden: {violations}"


@pytest.mark.unit
def test_core_dataclasses_are_frozen() -> None:
    from fnd.core import validation

    dc_classes = [
        obj
        for obj in vars(validation).values()
        if isinstance(obj, type) and dataclasses.is_dataclass(obj)
    ]
    assert dc_classes
    for cls in dc_classes:
        assert cls.__dataclass_params__.frozen is True, f"{cls.__name__} must be frozen"


@pytest.mark.unit
def test_agent_instruction_and_skill_paths_are_normalized() -> None:
    agents_md = (REPO_ROOT / "AGENTS.md").resolve()
    assert agents_md.is_file()
    for alias in ("GEMINI.md", "CLAUDE.md"):
        alias_path = REPO_ROOT / alias
        assert alias_path.is_symlink(), f"{alias} must symlink to AGENTS.md"
        assert alias_path.resolve() == agents_md

    for root in (REPO_ROOT / ".agents", REPO_ROOT / ".claude"):
        for sub in ("rules", "skills"):
            target = root / sub
            assert target.is_dir() and not target.is_symlink(), f"{target} must be a real dir"
        for skill_dir in (root / "skills").iterdir():
            if skill_dir.is_dir():
                assert not skill_dir.is_symlink(), f"{skill_dir} must not be a symlinked dir"
                assert (skill_dir / "SKILL.md").is_file()


@pytest.mark.unit
def test_web_ui_does_not_use_innerhtml_interpolation() -> None:
    html = (FND_ROOT / "static" / "index.html").read_text(encoding="utf8")
    assert ".innerHTML" not in html, "index.html must use safe DOM nodes, not innerHTML"


@pytest.mark.unit
def test_package_markers_and_static_assets_present() -> None:
    assert (FND_ROOT / "py.typed").is_file(), "PEP 561 py.typed marker required for typed wheel"
    assert (FND_ROOT / "static" / "index.html").is_file()
