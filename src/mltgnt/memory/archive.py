"""mltgnt.memory.archive — move old episodes to monthly archive files.

``<persona_dir>/episodes.jsonl`` lines older than ``now - keep_days`` are
appended to ``<persona_dir>/episodes/YYYY-MM.jsonl`` (the month of the line's
``ts``); the remaining lines replace ``episodes.jsonl`` through a tmp file and
``os.replace``.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from mltgnt._atomic_write import atomic_write_text
from mltgnt._jsonl_lines import numbered_jsonl_lines
from mltgnt.memory._format import (
    MemoryFormatError,
    entry_from_json,
    require_store_version,
    to_storage_datetime,
)

__all__ = ["archive_episodes"]


def archive_episodes(persona_dir: Path, *, now: datetime, keep_days: int = 90) -> int:
    """Archive episodes older than ``keep_days``. Returns the number of lines moved.

    A naive ``now`` is a time in the process timezone. A line that is not
    format version 2 raises ``MemoryFormatError`` and nothing is moved.
    """
    persona_dir = Path(persona_dir)
    require_store_version(persona_dir.parent)
    path = persona_dir / "episodes.jsonl"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return 0
    cutoff = to_storage_datetime(now) - timedelta(days=keep_days)
    keep: list[str] = []
    by_month: dict[str, list[str]] = {}
    for lineno, line in numbered_jsonl_lines(text):
        if not line.strip():
            continue
        try:
            ts = entry_from_json(line).ts
        except MemoryFormatError as exc:
            raise MemoryFormatError(f"{path}:{lineno}: {exc}", code=exc.code) from exc
        if ts < cutoff:
            by_month.setdefault(f"{ts.year:04d}-{ts.month:02d}", []).append(line)
        else:
            keep.append(line)
    moved = sum(len(lines) for lines in by_month.values())
    if not moved:
        return 0
    archive_dir = persona_dir / "episodes"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for month, lines in sorted(by_month.items()):
        with (archive_dir / f"{month}.jsonl").open("a", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))
    atomic_write_text(
        path,
        "".join(line + "\n" for line in keep),
        encoding="utf-8",
    )
    return moved
