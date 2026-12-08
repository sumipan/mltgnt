"""Convention: MltgntError subclasses declare unique machine-readable codes."""

from __future__ import annotations

import ast
import builtins
import importlib
import pkgutil
import re
from pathlib import Path

import mltgnt
from mltgnt.exceptions import MltgntError

_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")

# When adding entries, document why the class stays outside MltgntError.
_ALLOWED_OUTSIDE_BASE = {
    "agent/work_loop.py::WorkLoopDeadline": (
        "Host llm_call signals a deadline without reporting an application error."
    ),
}


def _base_exception_names() -> set[str]:
    names: set[str] = set()
    stack: list[type[BaseException]] = [BaseException]
    while stack:
        cls = stack.pop()
        names.add(cls.__name__)
        for sub in cls.__subclasses__():
            if sub.__module__ == builtins.__name__ or sub.__module__ == "exceptions":
                stack.append(sub)
    return names


def _class_base_names(node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for base in node.bases:
        if isinstance(base, ast.Name):
            names.add(base.id)
        elif isinstance(base, ast.Attribute):
            names.add(base.attr)
    return names


def _collect_module_classes(py_path: Path) -> list[tuple[str, set[str]]]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: list[tuple[str, set[str]]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            found.append((node.name, _class_base_names(node)))
    return found


def _inheritance_closure(
    by_name: dict[str, set[str]],
    seeds: set[str],
) -> set[str]:
    closed = set(seeds)
    changed = True
    while changed:
        changed = False
        for name, bases in by_name.items():
            if name in closed:
                continue
            if bases & closed:
                closed.add(name)
                changed = True
    return closed


def _exceptions_outside_base(src_root: Path, allowed: dict[str, str]) -> list[str]:
    by_name: dict[str, set[str]] = {}
    rel_paths: dict[str, str] = {}
    for py_path in sorted(src_root.rglob("*.py")):
        rel = py_path.relative_to(src_root).as_posix()
        for class_name, bases in _collect_module_classes(py_path):
            by_name[class_name] = bases
            rel_paths[class_name] = rel

    exc_seeds = _base_exception_names()
    exception_types = _inheritance_closure(by_name, exc_seeds)
    under_mltgnt = _inheritance_closure(by_name, {"MltgntError"})

    unlisted: list[str] = []
    for class_name, bases in sorted(by_name.items()):
        if class_name not in exception_types:
            continue
        if class_name in under_mltgnt:
            continue
        key = f"{rel_paths[class_name]}::{class_name}"
        if key in allowed:
            continue
        unlisted.append(key)
    return unlisted


def _iter_mltgnt_modules() -> list[str]:
    root = mltgnt.__file__
    assert root is not None
    package_root = root.rsplit("/", 1)[0]
    prefix = mltgnt.__name__ + "."
    names: list[str] = []
    for _importer, modname, _ispkg in pkgutil.walk_packages([package_root], prefix=prefix):
        if modname.endswith(".__main__"):
            continue
        names.append(modname)
    return names


def _collect_mltgnt_error_types() -> list[type[MltgntError]]:
    for modname in _iter_mltgnt_modules():
        importlib.import_module(modname)

    found: list[type[MltgntError]] = [MltgntError]
    stack: list[type[MltgntError]] = list(MltgntError.__subclasses__())
    while stack:
        sub = stack.pop()
        if not sub.__module__.startswith("mltgnt."):
            continue
        if sub in found:
            continue
        found.append(sub)
        stack.extend(sub.__subclasses__())
    return found


def test_all_mltgnt_error_subclasses_declare_unique_codes() -> None:
    """AC-3 — every mltgnt-defined MltgntError subtype has a unique code."""
    types = _collect_mltgnt_error_types()
    codes: dict[str, str] = {}
    errors: list[str] = []

    for cls in sorted(types, key=lambda c: f"{c.__module__}.{c.__name__}"):
        if "code" not in cls.__dict__:
            errors.append(f"{cls.__module__}.{cls.__name__}: missing class-level code")
            continue
        code = cls.__dict__["code"]
        if not isinstance(code, str) or not _CODE_RE.fullmatch(code):
            errors.append(f"{cls.__module__}.{cls.__name__}: invalid code {code!r}")
            continue
        owner = codes.get(code)
        if owner is not None:
            errors.append(
                f"duplicate code {code!r}: {owner} and {cls.__module__}.{cls.__name__}"
            )
        else:
            codes[code] = f"{cls.__module__}.{cls.__name__}"

    assert errors == []


def test_all_mltgnt_exception_classes_are_under_base() -> None:
    """Issue #9172 AC-3."""
    src_root = Path(mltgnt.__file__).parent
    assert _exceptions_outside_base(src_root, _ALLOWED_OUTSIDE_BASE) == []


def test_exceptions_outside_base_reports_unlisted_class(tmp_path: Path) -> None:
    """Issue #9172 AC-4."""
    (tmp_path / "bad.py").write_text(
        "class Bad(ValueError):\n    pass\n",
        encoding="utf-8",
    )
    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    (agent_dir / "work_loop.py").write_text(
        "class WorkLoopDeadline(Exception):\n    pass\n",
        encoding="utf-8",
    )
    allowed = {
        "agent/work_loop.py::WorkLoopDeadline": "deadline signal, not an application error",
    }
    assert _exceptions_outside_base(tmp_path, allowed) == ["bad.py::Bad"]
