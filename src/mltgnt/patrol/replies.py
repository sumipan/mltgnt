"""JSONL inbox for human thread replies (patrol ack pipeline)."""

from __future__ import annotations

import fcntl
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

__all__ = ["PatrolReply", "append_reply", "drop_before", "read_replies"]

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PatrolReply:
    space: str
    thread: str
    text: str
    at: datetime


def _path_for_day(inbox_dir: Path, day: date) -> Path:
    return inbox_dir / f"{day.isoformat()}.jsonl"


def _reply_to_row(reply: PatrolReply) -> dict[str, str]:
    if reply.at.tzinfo is None:
        raise ValueError("PatrolReply.at must be timezone-aware")
    return {
        "space": reply.space,
        "thread": reply.thread,
        "text": reply.text,
        "at": reply.at.isoformat(),
    }


def _row_to_reply(row: Mapping[str, object]) -> PatrolReply | None:
    try:
        space = str(row["space"])
        thread = str(row["thread"])
        text = str(row["text"])
        at = datetime.fromisoformat(str(row["at"]))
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
    return PatrolReply(space=space, thread=thread, text=text, at=at)


def append_reply(inbox_dir: Path, reply: PatrolReply) -> None:
    """Append one reply to the day file for ``reply.at``."""
    path = _path_for_day(inbox_dir, reply.at.date())
    line = json.dumps(_reply_to_row(reply), ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line)
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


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


def read_replies(
    inbox_dir: Path,
    offsets: Mapping[str, int],
    since: date,
) -> tuple[list[PatrolReply], dict[str, int]]:
    """Read complete JSONL lines from ``since`` onward; update byte offsets per file."""
    replies: list[PatrolReply] = []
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
                        replies.append(parsed)
        new_offsets[path.name] = offset
    return replies, new_offsets


def drop_before(inbox_dir: Path, day: date) -> None:
    """Delete ``YYYY-MM-DD.jsonl`` files strictly older than ``day``."""
    if not inbox_dir.is_dir():
        return
    for path in inbox_dir.iterdir():
        if not path.is_file() or path.suffix != ".jsonl":
            continue
        try:
            file_day = date.fromisoformat(path.stem)
        except ValueError:
            continue
        if file_day < day:
            path.unlink(missing_ok=True)
