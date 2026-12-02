"""Convention: MltgntError subclasses declare unique machine-readable codes."""

from __future__ import annotations

import importlib
import pkgutil
import re

import mltgnt
from mltgnt.exceptions import MltgntError

_CODE_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")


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
