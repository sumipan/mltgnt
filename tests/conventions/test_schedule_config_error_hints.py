"""Every ``ScheduleConfigError(...)`` call in the scheduler config code must carry a ``hint=``."""
from __future__ import annotations

import ast
from pathlib import Path

SCHEDULER = Path(__file__).resolve().parents[2] / "src" / "mltgnt" / "scheduler"
SOURCES = [SCHEDULER / "models.py", SCHEDULER / "loader.py"]


def find_hintless_schedule_errors(source: str) -> list[int]:
    """Return line numbers of ``ScheduleConfigError(...)`` calls without a usable ``hint=``."""
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name != "ScheduleConfigError":
            continue
        hints = [kw for kw in node.keywords if kw.arg == "hint"]
        if not hints or any(
            isinstance(kw.value, ast.Constant) and kw.value.value is None for kw in hints
        ):
            lines.append(node.lineno)
    return sorted(lines)


def test_scheduler_sources_have_no_hintless_schedule_error() -> None:
    for path in SOURCES:
        assert find_hintless_schedule_errors(path.read_text(encoding="utf-8")) == [], path


def test_scan_reports_injected_hintless_call() -> None:
    for path in SOURCES:
        source = path.read_text(encoding="utf-8")
        base_lines = source.count("\n") + 1
        injected = source + '\n\ndef _x():\n    return ScheduleConfigError("x")\n'
        found = find_hintless_schedule_errors(injected)
        assert len(found) == 1
        assert found[0] > base_lines


def test_scan_flags_only_the_call_without_hint() -> None:
    source = (
        "def f():\n"
        '    raise ScheduleConfigError("a")\n'
        "def g():\n"
        '    raise ScheduleConfigError("b", hint="fix it")\n'
        "def h():\n"
        '    raise ScheduleConfigError("c", hint=None)\n'
    )
    assert find_hintless_schedule_errors(source) == [2, 6]
