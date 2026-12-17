"""LG7: library logging configuration conventions."""
from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_MLTGNT = _REPO_ROOT / "src" / "mltgnt"

_LOGGING_CONFIG_ALLOWED: frozenset[str] = frozenset()

_CONFIG_ATTRS = frozenset({"basicConfig", "addHandler", "setLevel"})


def _module_from_src_path(path: str) -> str:
    parts = Path(path).with_suffix("").parts
    if parts[0] == "src":
        parts = parts[1:]
    return ".".join(parts)


def _logger_name_ok(node: ast.expr) -> bool:
    if isinstance(node, ast.Name) and node.id == "__name__":
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        name = node.value
        return name == "mltgnt" or name.startswith("mltgnt.")
    return False


def _collect_get_logger_aliases(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "logging":
            for alias in node.names:
                if alias.name == "getLogger":
                    names.add(alias.asname or alias.name)
    return names


def _is_get_logger_call(node: ast.Call, aliases: set[str]) -> bool:
    func = node.func
    if isinstance(func, ast.Attribute) and func.attr == "getLogger":
        return isinstance(func.value, ast.Name) and func.value.id == "logging"
    return isinstance(func, ast.Name) and func.id in aliases


def _violations(path: str, source: str) -> list[str]:
    tree = ast.parse(source, filename=path)
    module = _module_from_src_path(path)
    allowed_config = module in _LOGGING_CONFIG_ALLOWED
    get_logger_aliases = _collect_get_logger_aliases(tree)

    out: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        lineno = node.lineno

        if _is_get_logger_call(node, get_logger_aliases):
            if node.args and not _logger_name_ok(node.args[0]):
                out.append(
                    f"{path}:{lineno}: LG7 logging.getLogger must use __name__ "
                    "or an mltgnt.* string constant"
                )
            continue

        func = node.func
        if not isinstance(func, ast.Attribute):
            continue
        attr = func.attr
        if attr not in _CONFIG_ATTRS:
            continue
        if attr == "basicConfig":
            if not (
                isinstance(func.value, ast.Name) and func.value.id == "logging"
            ):
                continue
            if not allowed_config:
                out.append(
                    f"{path}:{lineno}: LG7 library code must not call logging.basicConfig"
                )
        elif not allowed_config:
            if attr == "addHandler":
                out.append(
                    f"{path}:{lineno}: LG7 library code must not call logger.addHandler"
                )
            elif attr == "setLevel":
                out.append(
                    f"{path}:{lineno}: LG7 library code must not call logger.setLevel"
                )
    return out


def test_src_follows_lg7() -> None:
    """Issue #10208 AC8."""
    violations: list[str] = []
    for py_path in sorted(_SRC_MLTGNT.rglob("*.py")):
        rel = py_path.relative_to(_REPO_ROOT).as_posix()
        violations.extend(_violations(rel, py_path.read_text(encoding="utf-8")))
    assert not violations, "\n".join(violations)


def test_violations_flags_library_logging_config() -> None:
    """Issue #10208 AC9."""
    cases = [
        "logging.basicConfig()",
        "h.addHandler(x)",
        "log.setLevel(10)",
        'logging.getLogger("other")',
    ]
    for snippet in cases:
        source = f"import logging\n{snippet}\n"
        found = _violations("src/mltgnt/x.py", source)
        assert len(found) == 1, snippet
        assert "src/mltgnt/x.py:2" in found[0]
        assert "LG7" in found[0]
