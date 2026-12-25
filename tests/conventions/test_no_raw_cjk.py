"""Convention: tracked text files contain no raw CJK characters.

Write CJK input in tests with backslash-u escapes or ``chr()``.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x1100, 0x11FF),
    (0x2E80, 0x9FFF),
    (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF),
    (0xFE30, 0xFE4F),
    (0xFF00, 0xFFEF),
    (0x20000, 0x3FFFF),
)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in CJK_RANGES)


def raw_cjk_lines(root: Path, paths: Iterable[str]) -> list[tuple[str, int, str]]:
    hits: list[tuple[str, int, str]] = []
    for path in paths:
        full = root / path
        if not full.is_file():
            continue
        data = full.read_bytes()
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if any(_is_cjk(ch) for ch in line):
                hits.append((path, number, ascii(line)))
    return hits


def _tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
        check=True,
        capture_output=True,
    )
    return [p.decode("utf-8") for p in result.stdout.split(b"\0") if p]


def test_tracked_files_have_no_raw_cjk() -> None:
    hits = raw_cjk_lines(REPO_ROOT, _tracked_files())
    message = "raw CJK found:\n" + "\n".join(f"{p}:{n}: {t}" for p, n, t in hits)
    assert hits == [], message


def test_raw_cjk_line_is_reported(tmp_path: Path) -> None:
    line = "x = '" + chr(0x65E5) + "'"
    (tmp_path / "a.py").write_text("# ascii\n" + line + "\n", encoding="utf-8")
    assert raw_cjk_lines(tmp_path, ["a.py"]) == [("a.py", 2, ascii(line))]


def test_escaped_cjk_is_not_reported(tmp_path: Path) -> None:
    line = "x = '" + "\\" + "u65e5" + "'"
    (tmp_path / "a.py").write_text("# ascii\n" + line + "\n", encoding="utf-8")
    assert raw_cjk_lines(tmp_path, ["a.py"]) == []


def test_all_hits_in_all_files_are_reported(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text(
        chr(0x65E5) + "\nok\n" + chr(0x65E5) + "\n", encoding="utf-8"
    )
    (tmp_path / "b.py").write_text("ok\n" + chr(0xAC00) + "\n", encoding="utf-8")
    hits = raw_cjk_lines(tmp_path, ["a.py", "b.py"])
    assert [(p, n) for p, n, _ in hits] == [("a.py", 1), ("a.py", 3), ("b.py", 2)]


def test_binary_file_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "bin.dat").write_bytes(b"\0" + chr(0x65E5).encode("utf-8"))
    assert raw_cjk_lines(tmp_path, ["bin.dat"]) == []
