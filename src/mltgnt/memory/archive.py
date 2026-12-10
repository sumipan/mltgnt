"""mltgnt.memory.archive — move old episodes to monthly archive files."""
from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

from mltgnt.memory._format import entry_from_json, entry_to_json, parse_jsonl, require_store_version

__all__ = ["archive_episodes"]


def archive_episodes(persona_dir: Path, *, now: datetime, keep_days: int = 90) -> int:
    """Archive episodes older than ``keep_days``. Returns the number of lines moved."""
    persona_dir = Path(persona_dir)
    require_store_version(persona_dir.parent)
    path = persona_dir / "episodes.jsonl"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return 0
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime.now().astimezone().tzinfo)
    cutoff = now - timedelta(days=keep_days)
    keep: list[str] = []
    by_month: dict[str, list[str]] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        entry = entry_from_json(line, line_no=line_no)
        ts = entry.ts
        if ts < cutoff:
            by_month.setdefault(ts.astimezone().strftime("%Y-%m"), []).append(entry_to_json(entry))
        else:
            keep.append(entry_to_json(entry))
    moved = sum(len(lines) for lines in by_month.values())
    if not moved:
        return 0
    archive_dir = persona_dir / "episodes"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for month, lines in sorted(by_month.items()):
        with (archive_dir / f"{month}.jsonl").open("a", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(line + "\n" for line in keep), encoding="utf-8")
    os.replace(tmp, path)
    return moved
