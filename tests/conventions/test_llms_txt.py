"""Convention tests for the repository ``llms.txt`` agent overview.

One test per acceptance criterion of the llms.txt contract. Wording and headings
other than the ``## Public modules`` / ``## CLI`` anchors are not pinned.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
from pathlib import Path

from .test_cli_commands_registered import extract_documented_commands, find_unregistered

REPO_ROOT = Path(__file__).resolve().parents[2]
_LLMS = REPO_ROOT / "llms.txt"

_NO_CJK_PATH = Path(__file__).resolve().parents[1] / "test_no_cjk.py"
_NO_CJK_SPEC = importlib.util.spec_from_file_location("_llms_txt_no_cjk", _NO_CJK_PATH)
assert _NO_CJK_SPEC is not None and _NO_CJK_SPEC.loader is not None
_NO_CJK = importlib.util.module_from_spec(_NO_CJK_SPEC)
_NO_CJK_SPEC.loader.exec_module(_NO_CJK)
_is_cjk = _NO_CJK._is_cjk

_MODULE_SPAN_RE = re.compile(r"`(mltgnt(?:\.[A-Za-z_][A-Za-z0-9_]*)*)`")


def _section_body(text: str, heading: str) -> str:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == heading)
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].startswith("## "):
            end = i
            break
    return "\n".join(lines[start + 1 : end])


def test_llms_txt_has_no_cjk() -> None:
    """``llms.txt`` contains no character matched by ``_is_cjk``."""
    text = _LLMS.read_text(encoding="utf-8")
    hits = [
        (lineno, char)
        for lineno, line in enumerate(text.splitlines(), start=1)
        for char in line
        if _is_cjk(ord(char))
    ]
    assert hits == [], f"CJK characters in {_LLMS}: {hits}"


def test_llms_txt_public_modules_import() -> None:
    """Every ``mltgnt*`` module listed under ``## Public modules`` imports."""
    body = _section_body(_LLMS.read_text(encoding="utf-8"), "## Public modules")
    modules = {
        m.group(1)
        for line in body.splitlines()
        if line.startswith("- ")
        for m in _MODULE_SPAN_RE.finditer(line)
    }
    assert modules, "expected at least one module under ## Public modules"
    for name in sorted(modules):
        importlib.import_module(name)


def _minimal_use_python_block(text: str) -> str:
    body = _section_body(text, "## Minimal use")
    match = re.search(r"```python\n(.*?)```", body, re.DOTALL)
    assert match is not None, "expected a ```python block under ## Minimal use"
    return match.group(1)


def test_llms_txt_minimal_use_runs() -> None:
    """``llms.txt`` Minimal use example runs without importing from top-level ``mltgnt``."""
    text = _LLMS.read_text(encoding="utf-8")
    block = _minimal_use_python_block(text)
    assert "from mltgnt import" not in block
    ns: dict[str, object] = {"__builtins__": __builtins__}
    exec(block, ns, ns)


def test_llms_txt_cli_documents_schedule_run_once() -> None:
    """``## CLI`` documents ``mltgnt schedule run-once`` (#10487)."""
    text = _LLMS.read_text(encoding="utf-8")
    section = _section_body(text, "## CLI")
    cmds = extract_documented_commands([section])
    assert ("schedule", "run-once") in cmds


def test_llms_txt_cli_commands_registered() -> None:
    """Every ``mltgnt <subcommand>`` in ``llms.txt`` exits 0 with ``--help``."""
    cmds = extract_documented_commands([_LLMS.read_text(encoding="utf-8")])
    assert cmds, "expected at least one documented CLI invocation"
    assert find_unregistered(cmds) == []
