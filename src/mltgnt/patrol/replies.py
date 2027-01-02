"""JSONL inbox for human thread replies (patrol ack pipeline)."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from ghdag.io import append_jsonl

__all__ = ["PatrolReply", "append_reply", "read_replies"]

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PatrolReply:
    space: str
    thread: str
    text: str
    at: datetime
    author: str | None = None


def _path_for_day(inbox_dir: Path, day: date) -> Path:
    return inbox_dir / f"{day.isoformat()}.jsonl"


def _reply_to_row(reply: PatrolReply) -> dict[str, str]:
    if reply.at.tzinfo is None:
        raise ValueError("PatrolReply.at must be timezone-aware")
    row = {
        "space": reply.space,
        "thread": reply.thread,
        "text": reply.text,
        "at": reply.at.isoformat(),
    }
    if reply.author is not None:
        row["author"] = reply.author
    return row


def _row_to_reply(row: Mapping[str, object]) -> PatrolReply | None:
    try:
        space = str(row["space"])
        thread = str(row["thread"])
        text = str(row["text"])
        at = datetime.fromisoformat(str(row["at"]))
        author = row.get("author")
        if author is not None and not isinstance(author, str):
            raise TypeError("author must be a string")
    except (KeyError, TypeError, ValueError):
        keys = ", ".join(sorted(str(k) for k in row)) if isinstance(row, dict) else "?"
        _log.warning(
            "[patrol replies] skip broken row (keys: %s); "
            "fix or delete the inbox line",
            keys,
        )
        return None
    if at.tzinfo is None:
        _log.warning(
            "[patrol replies] skip naive timestamp in row (keys: %s); "
            "add a timezone to `at`",
            ", ".join(sorted(str(k) for k in row)),
        )
        return None
    return PatrolReply(space=space, thread=thread, text=text, at=at, author=author)


def append_reply(inbox_dir: Path, reply: PatrolReply) -> None:
    """Append one reply to the day file for ``reply.at``."""
    path = _path_for_day(inbox_dir, reply.at.date())
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, _reply_to_row(reply))


def _sorted_day_files(inbox_dir: Path, *, since: date) -> list[Path]:
    if not inbox_dir.is_dir():
        return []
    out: list[tuple[date, Path]] = []
    for path in inbox_dir.glob("*.jsonl"):
        try:
            day = date.fromisoformat(path.stem)
        except ValueError:
            continue
        if day >= since:
            out.append((day, path))
    return [path for _, path in sorted(out)]


def _read_reply_entries(
    inbox_dir: Path,
    offsets: Mapping[str, int],
    since: date,
) -> tuple[list[tuple[PatrolReply, str, int]], dict[str, int]]:
    """Read replies with their file name and the byte offset just after their line.

    Also returns the final offsets, which cover broken lines after the last reply.
    """
    entries: list[tuple[PatrolReply, str, int]] = []
    new_offsets = dict(offsets)
    for path in _sorted_day_files(inbox_dir, since=since):
        offset = new_offsets.get(path.name, 0)
        with path.open("rb") as handle:
            handle.seek(offset)
            while True:
                raw = handle.readline()
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    break
                offset += len(raw)
                try:
                    row = json.loads(raw)
                except ValueError:
                    _log.warning(
                        "[patrol replies] skip broken line in %s; "
                        "fix or delete the line in that file",
                        path,
                    )
                    continue
                if isinstance(row, dict):
                    parsed = _row_to_reply(row)
                    if parsed is not None:
                        entries.append((parsed, path.name, offset))
        new_offsets[path.name] = offset
    return entries, new_offsets


def read_replies(
    inbox_dir: Path,
    offsets: Mapping[str, int],
    since: date,
) -> tuple[list[PatrolReply], dict[str, int]]:
    """Read complete JSONL lines from ``since`` onward; update byte offsets per file."""
    entries, new_offsets = _read_reply_entries(inbox_dir, offsets, since)
    return [reply for reply, _, _ in entries], new_offsets
