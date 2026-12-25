"""Convention: tests do not sleep on real time or patch the clock process-wide.

Flagged calls (found with ``ast``, so strings that merely contain such text
are ignored):

* ``time.sleep(...)``
* ``setattr`` / ``patch`` / ``object`` (bare or as attribute) that replace
  ``time.sleep``, ``time.time`` or ``time.monotonic`` on the ``time`` module.

Patching a name inside a module of this package is accepted. Files in
``known_real_time_waits.txt`` are tolerated; the list must not grow, and an
entry whose file no longer violates must be removed.
"""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOW_LIST = Path(__file__).resolve().parent / "known_real_time_waits.txt"

_PATCH_FUNCS = {"setattr", "patch", "object"}
_CLOCK_NAMES = {"sleep", "time", "monotonic"}
_CLOCK_TARGETS = {"time.sleep", "time.time", "time.monotonic"}


def _func_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_str(node: ast.expr, values: set[str]) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in values


def _match(call: ast.Call) -> bool:
    func = call.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "sleep"
        and isinstance(func.value, ast.Name)
        and func.value.id == "time"
    ):
        return True
    if _func_name(func) not in _PATCH_FUNCS or not call.args:
        return False
    first = call.args[0]
    if isinstance(first, ast.Name) and first.id == "time":
        return len(call.args) > 1 and _is_str(call.args[1], _CLOCK_NAMES)
    return _is_str(first, _CLOCK_TARGETS)


def real_time_waits(root: Path, paths: Iterable[str]) -> list[tuple[str, int, str]]:
    hits: list[tuple[str, int, str]] = []
    for path in paths:
        full = root / path
        if not full.is_file():
            continue
        tree = ast.parse(full.read_text(encoding="utf-8"), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _match(node):
                hits.append((path, node.lineno, ast.unparse(node)))
    return sorted(hits, key=lambda h: (h[0], h[1]))


def _tracked_test_files() -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "tests"],
        check=True,
        capture_output=True,
    )
    names = [p.decode("utf-8") for p in result.stdout.split(b"\0") if p]
    return [n for n in names if n.endswith(".py")]


def _allow_listed() -> set[str]:
    entries: set[str] = set()
    for line in ALLOW_LIST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        entries.add(line.split("#", 1)[0].strip())
    return entries


def test_tests_do_not_wait_on_real_time() -> None:
    allowed = _allow_listed()
    hits = [h for h in real_time_waits(REPO_ROOT, _tracked_test_files()) if h[0] not in allowed]
    message = "real-time waits found:\n" + "\n".join(f"{p}:{n}: {t}" for p, n, t in hits)
    assert hits == [], message


def test_allow_listed_files_still_violate() -> None:
    stale = [p for p in sorted(_allow_listed()) if not real_time_waits(REPO_ROOT, [p])]
    assert stale == [], f"no longer violate; remove from known_real_time_waits.txt: {stale}"


def test_direct_sleep_is_reported(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("import time\n\ntime.sleep(0.1)\n", encoding="utf-8")
    hits = real_time_waits(tmp_path, ["a.py"])
    assert [(p, n) for p, n, _ in hits] == [("a.py", 3)]


def test_process_wide_sleep_patch_is_reported(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text(
        "def t(monkeypatch, mock, time, fake):\n"
        '    monkeypatch.setattr("time.sleep", fake)\n'
        '    monkeypatch.setattr(time, "monotonic", fake)\n'
        '    mock.patch("time.time")\n',
        encoding="utf-8",
    )
    hits = real_time_waits(tmp_path, ["a.py"])
    assert [n for _, n, _ in hits] == [2, 3, 4]


def test_module_local_sleep_patch_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text(
        "def t(monkeypatch, runner, fake):\n"
        '    monkeypatch.setattr("mltgnt.scheduler.runner.time.sleep", fake)\n'
        '    monkeypatch.setattr(runner, "sleep", fake)\n'
        '    child = "import time; time.sleep(60)"\n',
        encoding="utf-8",
    )
    assert real_time_waits(tmp_path, ["a.py"]) == []
