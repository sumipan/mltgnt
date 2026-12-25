"""Every ``raise ConfigError(...)`` in ``mltgnt.config`` must carry a ``hint=``."""
from __future__ import annotations

import ast
from pathlib import Path

CONFIG_SOURCE = Path(__file__).resolve().parents[2] / "src" / "mltgnt" / "config" / "__init__.py"


def find_hintless_config_errors(source: str) -> list[int]:
    """Return line numbers of ``raise ConfigError(...)`` without a usable ``hint=``."""
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Raise) or not isinstance(node.exc, ast.Call):
            continue
        func = node.exc.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name != "ConfigError":
            continue
        hints = [kw for kw in node.exc.keywords if kw.arg == "hint"]
        if not hints or any(
            isinstance(kw.value, ast.Constant) and kw.value.value is None for kw in hints
        ):
            lines.append(node.lineno)
    return sorted(lines)


def test_config_module_has_no_hintless_config_error() -> None:
    assert find_hintless_config_errors(CONFIG_SOURCE.read_text(encoding="utf-8")) == []


def test_scan_reports_injected_hintless_raise() -> None:
    source = CONFIG_SOURCE.read_text(encoding="utf-8")
    base_lines = source.count("\n") + 1
    injected = source + (
        '\n\ndef _injected() -> None:\n    raise ConfigError("x", code="X")\n'
    )
    found = find_hintless_config_errors(injected)
    assert len(found) == 1
    assert found[0] > base_lines
