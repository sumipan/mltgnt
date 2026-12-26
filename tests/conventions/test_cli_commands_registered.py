"""Commands that README, llms.txt and error hints tell a user to type must exist."""
from __future__ import annotations

import ast
import contextlib
import io
import re
from pathlib import Path

from mltgnt.cli.main import main

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "mltgnt"
PROGRAM = r"(?:python -m mltgnt|mltgnt)"

_FENCE = re.compile(r"^\s*(```|~~~)")
_FENCE_LINE = re.compile(r"^(?:\$ )?" + PROGRAM + r" (.*)$")
_INLINE = re.compile(r"`([^`\n]+)`")
_INLINE_CMD = re.compile(r"^" + PROGRAM + r" (.*)$")
_TEXT_CMD = re.compile(r"(?<![A-Za-z0-9./\[\-_])" + PROGRAM + r" (.*)")
_WORD = re.compile(r"[a-z][a-z0-9-]*")
_STRIP = "'\"`.,;:)"


def command_words(rest: str) -> list[str]:
    words: list[str] = []
    for raw in rest.split():
        word = raw.rstrip(_STRIP)
        if not _WORD.fullmatch(word):
            break
        words.append(word)
        if word != raw:
            break
    return words


def commands_in_markdown(text: str) -> list[tuple[int, list[str]]]:
    found: list[tuple[int, list[str]]] = []
    in_fence = False
    for lineno, line in enumerate(text.splitlines(), start=1):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            m = _FENCE_LINE.match(line.strip())
            if m:
                words = command_words(m.group(1))
                if words:
                    found.append((lineno, words))
            continue
        for span in _INLINE.finditer(line):
            m = _INLINE_CMD.match(span.group(1).strip())
            if m:
                words = command_words(m.group(1))
                if words:
                    found.append((lineno, words))
    return found


def commands_in_text(text: str) -> list[list[str]]:
    result = []
    for m in _TEXT_CMD.finditer(text):
        words = command_words(m.group(1))
        if words:
            result.append(words)
    return result


def _string_of(node: ast.expr) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            v.value
            if isinstance(v, ast.Constant) and isinstance(v.value, str)
            else "{}"
            for v in node.values
        )
    return None


def _target_name(target: ast.expr) -> str:
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return ""


def hint_strings(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    out: list[tuple[int, str]] = []

    def add(node: ast.expr | None) -> None:
        if node is None:
            return
        text = _string_of(node)
        if text is not None:
            out.append((node.lineno, text))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "hint":
                    add(kw.value)
        elif isinstance(node, ast.Assign):
            if any("hint" in _target_name(t).lower() for t in node.targets):
                add(node.value)
        elif isinstance(node, ast.AnnAssign):
            if "hint" in _target_name(node.target).lower():
                add(node.value)
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and "hint" in node.name.lower()
        ):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return):
                    add(sub.value)
    return sorted(out)


def command_exits_ok(words: list[str]) -> bool:
    out, err = io.StringIO(), io.StringIO()
    code: object = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            main([*words, "--help"])
        except SystemExit as exc:
            code = exc.code
    return code in (0, None)


def check_markdown(label: str, text: str) -> list[str]:
    return [
        f"{label}:{lineno}: mltgnt {' '.join(words)}"
        for lineno, words in commands_in_markdown(text)
        if not command_exits_ok(words)
    ]


def check_source(label: str, source: str) -> list[str]:
    failures = []
    for lineno, text in hint_strings(source):
        for words in commands_in_text(text):
            if not command_exits_ok(words):
                failures.append(f"{label}:{lineno}: mltgnt {' '.join(words)}")
    return failures


def _hint_commands() -> list[tuple[str, int, list[str]]]:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        rel = str(path.relative_to(ROOT))
        for lineno, text in hint_strings(path.read_text(encoding="utf-8")):
            for words in commands_in_text(text):
                found.append((rel, lineno, words))
    return found


def test_guided_commands_exist() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    llms = (ROOT / "llms.txt").read_text(encoding="utf-8")
    hints = _hint_commands()
    assert commands_in_markdown(readme)
    assert commands_in_markdown(llms)
    assert hints
    failures = check_markdown("README.md", readme) + check_markdown("llms.txt", llms)
    failures += [
        f"{rel}:{lineno}: mltgnt {' '.join(words)}"
        for rel, lineno, words in hints
        if not command_exits_ok(words)
    ]
    assert failures == []


def test_hint_collector_finds_known_hints() -> None:
    found = {" ".join(words) for _, _, words in _hint_commands()}
    assert "memory migrate" in found
    assert "conversation migrate" in found
    assert "schema show hub-server-config" in found


_VALID_MD = "```bash\nmltgnt schema show hub-server-config\n```\n\nUse `mltgnt run` here.\n"


def test_markdown_reports_unknown_command() -> None:
    assert check_markdown("x.md", _VALID_MD) == []
    text = _VALID_MD + "\n`mltgnt no-such-command`\n"
    lineno = text.count("\n")
    assert check_markdown("x.md", text) == [f"x.md:{lineno}: mltgnt no-such-command"]


def test_markdown_reports_unknown_subcommand() -> None:
    text = _VALID_MD + "\n```\n$ mltgnt schema no-such-sub\n```\n"
    failures = check_markdown("x.md", text)
    assert len(failures) == 1
    assert failures[0].endswith("mltgnt schema no-such-sub")


def test_hint_reports_unknown_command() -> None:
    source = (
        "def f(v):\n"
        "    raise X(\"m\", hint=\"run 'mltgnt no-such-command'\")\n"
        "def g(v):\n"
        "    raise X(\"m\", hint=f\"mltgnt no-such-command --x {v}\")\n"
    )
    assert check_source("s.py", source) == [
        "s.py:2: mltgnt no-such-command",
        "s.py:4: mltgnt no-such-command",
    ]
