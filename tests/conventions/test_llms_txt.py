"""Convention tests for the repository ``llms.txt`` agent overview.

Refs sumipan/mltgnt#8375.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import re
from pathlib import Path

import mltgnt

from .test_cli_commands_registered import extract_documented_commands, find_unregistered

REPO_ROOT = Path(__file__).resolve().parents[2]
_LLMS = REPO_ROOT / "llms.txt"

_NO_CJK_PATH = Path(__file__).resolve().parents[1] / "test_no_cjk.py"
_NO_CJK_SPEC = importlib.util.spec_from_file_location("test_no_cjk", _NO_CJK_PATH)
assert _NO_CJK_SPEC is not None and _NO_CJK_SPEC.loader is not None
_NO_CJK = importlib.util.module_from_spec(_NO_CJK_SPEC)
_NO_CJK_SPEC.loader.exec_module(_NO_CJK)
_is_cjk = _NO_CJK._is_cjk

_REQUIRED_SECTIONS = (
    "## Docs",
    "## Public modules",
    "## Minimal use",
    "## Do not",
    "## Errors",
    "## CLI",
    "## Optional",
)

_MODULE_IN_BACKTICKS = re.compile(r"`(mltgnt(?:\.[a-z_]+)?)`")


def _section_body(text: str, heading: str) -> str:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("## "):
            end = i
            break
    return "\n".join(lines[start:end])


def _public_module_packages() -> set[str]:
    names = {"mltgnt"}
    for info in pkgutil.iter_modules(mltgnt.__path__):
        if not info.ispkg:
            continue
        module = importlib.import_module(f"mltgnt.{info.name}")
        all_names = getattr(module, "__all__", None)
        if all_names:
            names.add(f"mltgnt.{info.name}")
    return names


def _documented_public_modules(text: str) -> set[str]:
    body = _section_body(text, "## Public modules")
    modules: set[str] = set()
    for line in body.splitlines():
        if not line.startswith("- "):
            continue
        for match in _MODULE_IN_BACKTICKS.finditer(line):
            modules.add(match.group(1))
    return modules


def test_llms_txt_lists_required_sections_in_order() -> None:
    """The overview includes the agent-oriented section headings in the prescribed order."""
    text = _LLMS.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "# mltgnt"
    assert any(line.startswith("> ") for line in text.splitlines())

    positions = [text.index(heading) for heading in _REQUIRED_SECTIONS]
    assert positions == sorted(positions), "section headings are out of order"

    documented = _documented_public_modules(text)
    expected = _public_module_packages()
    assert documented == expected, f"missing={expected - documented}, extra={documented - expected}"


def test_llms_txt_contains_no_cjk_characters() -> None:
    """``llms.txt`` stays ASCII-only for agent consumption."""
    text = _LLMS.read_text(encoding="utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
        for char in line:
            if _is_cjk(ord(char)):
                raise AssertionError(f"{_LLMS}:{lineno}: CJK character in llms.txt")


def test_llms_txt_documented_cli_commands_are_registered() -> None:
    """Every ``mltgnt …`` command named under ``## CLI`` accepts ``--help``."""
    text = _LLMS.read_text(encoding="utf-8")
    cli_body = _section_body(text, "## CLI")
    cmds = extract_documented_commands([cli_body])
    assert cmds, "expected at least one documented CLI invocation"
    assert find_unregistered(cmds) == []
