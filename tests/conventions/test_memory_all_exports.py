"""Imports from the checked memory and conversation modules use only names in ``__all__``."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
ROOT = SRC / "mltgnt"

CHECKED = {
    "mltgnt.memory._format",
    "mltgnt.memory._commit",
    "mltgnt.memory.dream._format",
    "mltgnt.memory.dream",
    "mltgnt.memory.dream.api",
    "mltgnt.memory.dream.selector",
    "mltgnt.memory.dream.synthesizer",
    "mltgnt.memory",
    "mltgnt.memory.semantic",
    "mltgnt.memory.reflect_job",
    "mltgnt.memory.reflection",
    "mltgnt.memory.core_render",
    "mltgnt.memory.context",
    "mltgnt.memory.tools",
    "mltgnt.memory.episodes",
    "mltgnt.memory.archive",
    "mltgnt.conversation.session_store",
    "mltgnt.conversation.thread_queue",
}


def _module_name(path: Path) -> tuple[str, bool]:
    rel = path.relative_to(SRC).with_suffix("")
    parts = list(rel.parts)
    is_pkg = parts[-1] == "__init__"
    if is_pkg:
        parts.pop()
    return ".".join(parts), is_pkg


def _resolve(node: ast.ImportFrom, module: str, is_pkg: bool) -> str | None:
    if node.level == 0:
        return node.module
    pkg = module.split(".")
    if not is_pkg:
        pkg = pkg[:-1]
    drop = node.level - 1
    if drop:
        if drop >= len(pkg):
            return None
        pkg = pkg[:-drop]
    if node.module:
        pkg = pkg + node.module.split(".")
    return ".".join(pkg)


def _declared_all(tree: ast.Module) -> set[str] | None:
    for stmt in tree.body:
        value = None
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets
        ):
            value = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "__all__"
        ):
            value = stmt.value
        if isinstance(value, (ast.List, ast.Tuple)):
            return {
                e.value
                for e in value.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            }
    return None


def _is_submodule(module: str, name: str) -> bool:
    base = SRC.joinpath(*module.split("."))
    return (base / f"{name}.py").is_file() or (base / name / "__init__.py").is_file()


def _exports(module: str) -> set[str] | None:
    base = SRC.joinpath(*module.split("."))
    path = base / "__init__.py" if base.is_dir() else base.with_suffix(".py")
    if not path.is_file():
        return None
    return _declared_all(ast.parse(path.read_text(encoding="utf-8")))


def missing_imports(source: str, module: str, is_pkg: bool = False) -> list[tuple[str, str]]:
    """Return (module, name) pairs imported from a checked module but absent from its ``__all__``."""
    found: list[tuple[str, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ImportFrom):
            continue
        target = _resolve(node, module, is_pkg)
        if target not in CHECKED:
            continue
        exported = _exports(target)
        if exported is None:
            continue
        for alias in node.names:
            if alias.name == "*":
                continue
            if alias.name not in exported and not _is_submodule(target, alias.name):
                found.append((target, alias.name))
    return found


def test_imports_use_declared_names() -> None:
    problems: list[str] = []
    for path in sorted(ROOT.rglob("*.py")):
        module, is_pkg = _module_name(path)
        for target, name in missing_imports(path.read_text(encoding="utf-8"), module, is_pkg):
            problems.append(f"{module} imports {name} from {target}")
    assert not problems, "\n".join(problems)


def test_helper_reports_missing_name() -> None:
    source = (
        "def f():\n"
        "    from mltgnt.memory.dream.selector import DreamSelector, not_exported_name\n"
    )
    assert missing_imports(source, "mltgnt.other") == [
        ("mltgnt.memory.dream.selector", "not_exported_name")
    ]


def test_helper_resolves_relative_imports() -> None:
    source = "from ._commit import not_exported_name\n"
    assert missing_imports(source, "mltgnt.memory.api") == [
        ("mltgnt.memory._commit", "not_exported_name")
    ]
