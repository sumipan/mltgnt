"""src/mltgnt does not print outside cli/ and never configures logging for the host."""
import ast
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "mltgnt"

_LOGGING_CONFIG = {"basicConfig", "setLevel", "addHandler"}


def print_call_lines(source: str) -> list[int]:
    return sorted(
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
    )


def logging_config_call_lines(source: str) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in _LOGGING_CONFIG:
            lines.append(node.lineno)
        elif isinstance(func, ast.Name) and func.id in _LOGGING_CONFIG:
            lines.append(node.lineno)
    return sorted(lines)


def scan(root: Path) -> list[str]:
    out: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8")
        if not rel.startswith("cli/"):
            out.extend(f"{rel}:{n}: print call" for n in print_call_lines(source))
        out.extend(f"{rel}:{n}: logging configuration call" for n in logging_config_call_lines(source))
    return out


def test_library_has_no_print_or_logging_config_calls():
    assert scan(SRC) == []


def test_scan_reports_added_print_call(tmp_path):
    root = tmp_path / "mltgnt"
    shutil.copytree(SRC, root)
    with (root / "skill" / "runner.py").open("a", encoding="utf-8") as f:
        f.write('\nprint("x")\n')
    result = scan(root)
    assert len(result) == 1
    assert result[0].startswith("skill/runner.py:")


def test_scan_reports_added_basic_config_call(tmp_path):
    root = tmp_path / "mltgnt"
    shutil.copytree(SRC, root)
    with (root / "cli" / "main.py").open("a", encoding="utf-8") as f:
        f.write("\nimport logging\nlogging.basicConfig()\n")
    result = scan(root)
    assert len(result) == 1
    assert result[0].startswith("cli/main.py:")


def test_print_in_string_or_comment_is_not_reported():
    assert print_call_lines('X = "print(1)"\n# print(2)\n') == []
    assert print_call_lines("def f():\n    print(1)\n") == [2]


def test_print_under_cli_is_allowed(tmp_path):
    (tmp_path / "cli").mkdir()
    (tmp_path / "cli" / "a.py").write_text("print(1)\n", encoding="utf-8")
    assert scan(tmp_path) == []
