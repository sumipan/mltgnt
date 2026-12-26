"""src/mltgnt writes, replaces and locks files through ghdag.io, except for the listed sites."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "mltgnt"

ALLOWED: dict[tuple[str, str], str] = {
    ("bridges/ghdag_bridge.py", "open-write"): "result file inside a TemporaryDirectory handed to parse_fanout_spec",
    ("cli/skill.py", "write_text"): "user-chosen --out file of a CLI command",
    ("conversation/thread_queue.py", "os.replace"): "moves a rejected inbox file; a move, not a write",
    ("daemon/_pidlock.py", "fcntl"): "PID lock holds an flock for the process lifetime",
    ("daemon/_pidlock.py", "write_text"): "PID file fallback when fcntl is missing",
    ("media/webchat/push.py", "fcntl"): "best-effort flock that must work when fcntl is missing",
    ("memory/api.py", "O_EXCL"): "memory lock needs a wait limit and removes stale lock files left by dead holders",
    ("skill/command_tools.py", "write_text"): "executable shim script, chmod follows",
}


def _mode_is_write(mode: ast.expr | None) -> bool:
    return (
        isinstance(mode, ast.Constant)
        and isinstance(mode.value, str)
        and any(c in mode.value for c in "wx+")
    )


def _kw_mode(call: ast.Call) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == "mode":
            return kw.value
    return None


def _forbidden_hits(path: Path) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                if func.attr == "write_text":
                    hits.append((node.lineno, "write_text"))
                elif func.attr == "replace" and isinstance(func.value, ast.Name) and func.value.id == "os":
                    hits.append((node.lineno, "os.replace"))
                elif func.attr == "open" and not (
                    isinstance(func.value, ast.Name) and func.value.id == "os"
                ):
                    mode = node.args[0] if node.args else _kw_mode(node)
                    if _mode_is_write(mode):
                        hits.append((node.lineno, "open-write"))
            elif isinstance(func, ast.Name) and func.id == "open":
                mode = node.args[1] if len(node.args) > 1 else _kw_mode(node)
                if _mode_is_write(mode):
                    hits.append((node.lineno, "open-write"))
        elif isinstance(node, ast.Attribute):
            if node.attr == "O_EXCL" and isinstance(node.value, ast.Name) and node.value.id == "os":
                hits.append((node.lineno, "O_EXCL"))
        elif isinstance(node, ast.ImportFrom):
            if node.module == "os" and any(a.name == "replace" for a in node.names):
                hits.append((node.lineno, "os.replace"))
            if node.module == "os" and any(a.name == "O_EXCL" for a in node.names):
                hits.append((node.lineno, "O_EXCL"))
            elif node.module == "fcntl":
                hits.append((node.lineno, "fcntl"))
        elif isinstance(node, ast.Import):
            if any(a.name == "fcntl" for a in node.names):
                hits.append((node.lineno, "fcntl"))
    return hits


def _all_hits() -> list[tuple[str, int, str]]:
    out = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        for lineno, prim in _forbidden_hits(path):
            out.append((rel, lineno, prim))
    return out


def test_src_uses_ghdag_io_for_file_primitives():
    bad = [
        f"{rel}:{lineno} {prim}"
        for rel, lineno, prim in _all_hits()
        if (rel, prim) not in ALLOWED
    ]
    assert bad == [], "use ghdag.io helpers instead:\n" + "\n".join(bad)


def test_allowed_entries_still_exist():
    present = {(rel, prim) for rel, _, prim in _all_hits()}
    stale = [key for key in ALLOWED if key not in present]
    assert stale == [], f"remove migrated sites from ALLOWED: {stale}"
    for key, reason in ALLOWED.items():
        assert reason.strip() and "\n" not in reason, key


def test_scanner_reports_each_forbidden_primitive(tmp_path):
    f = tmp_path / "snippet.py"
    f.write_text(
        "Path(p).write_text('x')\n"
        "open(p, 'w')\n"
        "Path(p).open(mode='w')\n"
        "os.replace(a, b)\n"
        "from os import replace\n"
        "import fcntl\n"
        "from fcntl import flock\n"
        "fd = os.open(p, os.O_CREAT | os.O_EXCL)\n"
        "from os import O_EXCL\n",
        encoding="utf-8",
    )
    assert sorted(_forbidden_hits(f)) == [
        (1, "write_text"),
        (2, "open-write"),
        (3, "open-write"),
        (4, "os.replace"),
        (5, "os.replace"),
        (6, "fcntl"),
        (7, "fcntl"),
        (8, "O_EXCL"),
        (9, "O_EXCL"),
    ]


def test_scanner_ignores_allowed_calls(tmp_path):
    f = tmp_path / "snippet.py"
    f.write_text(
        "atomic_write_text(p, 'x')\n"
        "mod.atomic_write_text(p, 'x')\n"
        "open(p)\n"
        "open(p, 'r')\n"
        "Path(p).open('a')\n"
        "os.open(p, os.O_RDONLY)\n"
        "s = 'write_text'\n",
        encoding="utf-8",
    )
    assert _forbidden_hits(f) == []
