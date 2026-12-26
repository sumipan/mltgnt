"""Append-only JSONL message store (one file per day). Shared by webchat and hub."""

from __future__ import annotations

import json
import logging
import secrets
import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any, NamedTuple

from ghdag.io import append_jsonl

__all__: list[str] = ["JsonlMessageStore", "MemoryMessageStore", "MESSAGE_KINDS", "parse_event_id"]

_MEMORY_MAX_ROWS = 100

_log = logging.getLogger(__name__)

KINDS = ("message", "update", "status", "bookmark", "reaction")
MESSAGE_KINDS = ("message", "update", "status")

_ROW_FIELD_KEYS = frozenset(
    {
        "ts",
        "message_id",
        "author",
        "text",
        "thread_ts",
        "kind",
        "status",
        "task_uuid",
        "bookmarked",
        "reaction",
        "files",
    }
)
_DERIVED_ROW_KEYS = frozenset(
    {
        "bookmarked",
        "reactions",
        "reply_count",
        "last_reply_ts",
        "participants",
    }
)


def parse_event_id(value: str | None) -> tuple[date, int] | None:
    """``<YYYY-MM-DD>:<offset>`` -> ``(day, offset)``; None when missing or malformed."""
    if not value:
        return None
    day_text, sep, offset_text = value.partition(":")
    if not sep:
        return None
    try:
        day = date.fromisoformat(day_text)
        offset = int(offset_text)
    except ValueError:
        return None
    if offset < 0:
        return None
    return day, offset


def _now() -> datetime:
    return datetime.now().astimezone()


def _latest_per_id(rows: Iterable[dict[str, Any]], *, kinds: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        if kinds is not None and row.get("kind") not in kinds:
            continue
        message_id = row.get("message_id")
        if isinstance(message_id, str) and message_id:
            latest[message_id] = row
    return list(latest.values())


def _posted_before(row: dict[str, Any], before: datetime) -> bool:
    ts = row.get("ts")
    if not isinstance(ts, str):
        return False
    try:
        posted = datetime.fromisoformat(ts)
    except ValueError:
        return False
    if (posted.tzinfo is None) != (before.tzinfo is None):
        posted = posted.replace(tzinfo=None)
        before = before.replace(tzinfo=None)
    return posted < before


def _enrich_row(
    row: dict[str, Any],
    bookmarks: dict[str, bool],
    reactions: dict[str, list[str]],
    summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    message_id = row.get("message_id")
    if not isinstance(message_id, str):
        return row
    out = dict(row)
    out["bookmarked"] = bookmarks.get(message_id, False)
    out["reactions"] = list(reactions.get(message_id, []))
    if row.get("thread_ts"):
        out["reply_count"] = 0
        out["last_reply_ts"] = None
        out["participants"] = []
    else:
        summary = summaries.get(message_id, {})
        out["reply_count"] = int(summary.get("reply_count", 0))
        out["last_reply_ts"] = summary.get("last_reply_ts")
        out["participants"] = list(summary.get("participants", []))
    return out


def _extra_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    skip = _ROW_FIELD_KEYS | _DERIVED_ROW_KEYS
    return {k: v for k, v in row.items() if k not in skip}


class JsonlMessageStore:
    """Day-file JSONL store under ``store_dir``. ``clock`` decides ``ts`` and the day file."""

    def __init__(self, store_dir: Path, *, clock: Callable[[], datetime] = _now) -> None:
        self._dir = Path(store_dir)
        self._clock = clock
        self._lock = threading.Lock()

    def today(self) -> date:
        return self._clock().date()

    def path_for(self, day: date) -> Path:
        return self._dir / f"{day.isoformat()}.jsonl"

    def append(
        self,
        *,
        message_id: str,
        author: str,
        text: str,
        thread_ts: str | None = None,
        kind: str = "message",
        status: str | None = None,
        task_uuid: str | None = None,
        bookmarked: bool | None = None,
        reaction: str | None = None,
        files: list[dict[str, Any]] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one row to today's file and return it. OSError propagates to the caller."""
        if kind not in KINDS:
            raise ValueError(f"unknown kind: {kind!r}")
        now = self._clock()
        row: dict[str, Any] = {
            "ts": now.isoformat(timespec="microseconds"),
            "message_id": message_id,
            "author": author,
            "text": text,
            "thread_ts": thread_ts,
            "kind": kind,
            "status": status,
            "task_uuid": task_uuid,
        }
        if bookmarked is not None:
            row["bookmarked"] = bookmarked
        if reaction is not None:
            row["reaction"] = reaction
        if files:
            row["files"] = [dict(f) for f in files]
        if extra:
            overlap = extra.keys() & (_ROW_FIELD_KEYS | _DERIVED_ROW_KEYS)
            if overlap:
                raise ValueError(f"extra contains reserved keys: {sorted(overlap)!r}")
            row.update(extra)
        self._write_row(now.date(), row)
        return row

    def _write_row(self, day: date, row: dict[str, Any]) -> None:
        path = self.path_for(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(path, row)

    def revise(self, message_id: str, kind: str, **changes: Any) -> dict[str, Any] | None:
        """Append a new snapshot of ``message_id`` with ``changes``; None when the id is unknown."""
        with self._lock:
            current = self.latest(message_id)
            if current is None:
                return None
            fields: dict[str, Any] = {
                k: current.get(k) for k in ("author", "text", "thread_ts", "status", "task_uuid")
            }
            fields.update(changes)
            return JsonlMessageStore.append(
                self,
                message_id=message_id,
                kind=kind,
                author=str(fields["author"] or ""),
                text=str(fields["text"] or ""),
                thread_ts=fields["thread_ts"],
                status=fields["status"],
                task_uuid=fields["task_uuid"],
                files=current.get("files"),
                extra=_extra_from_row(current),
            )

    def read_from(self, day: date, offset: int = 0) -> tuple[list[tuple[int, dict[str, Any]]], int]:
        path = self.path_for(day)
        if not path.is_file():
            return [], offset
        out: list[tuple[int, dict[str, Any]]] = []
        with path.open("rb") as f:
            f.seek(offset)
            while True:
                raw = f.readline()
                if not raw.endswith(b"\n"):
                    break
                offset += len(raw)
                try:
                    row = json.loads(raw)
                except ValueError:
                    _log.warning(
                        "[jsonl store] skip broken line in %s; remove or repair the file",
                        path,
                    )
                    continue
                if isinstance(row, dict):
                    out.append((offset, row))
        return out, offset

    def _rows(self, day: date) -> list[dict[str, Any]]:
        return [row for _, row in self.read_from(day)[0]]

    def _all_rows(self) -> list[dict[str, Any]]:
        return [row for day in self.days() for row in self._rows(day)]

    def days(self) -> list[date]:
        out: list[date] = []
        if not self._dir.is_dir():
            return out
        for path in self._dir.glob("*.jsonl"):
            try:
                out.append(date.fromisoformat(path.stem))
            except ValueError:
                continue
        return sorted(out)

    def next_day(self, day: date) -> date | None:
        """Return the next readable day without skipping retained intermediate files."""
        today = self.today()
        candidates = [candidate for candidate in self.days() if day < candidate <= today]
        if candidates:
            return candidates[0]
        if day < today:
            return today
        return None

    def _bookmark_state(self) -> dict[str, bool]:
        state: dict[str, bool] = {}
        for row in self._all_rows():
            if row.get("kind") == "bookmark" and isinstance(row.get("bookmarked"), bool):
                message_id = row.get("message_id")
                if isinstance(message_id, str) and message_id:
                    state[message_id] = row["bookmarked"]
        return state

    def _reaction_state(self) -> dict[str, list[str]]:
        state: dict[str, list[str]] = {}
        for row in self._all_rows():
            if row.get("kind") != "reaction":
                continue
            message_id = row.get("message_id")
            reaction = row.get("reaction")
            if isinstance(message_id, str) and message_id and isinstance(reaction, str) and reaction:
                state.setdefault(message_id, []).append(reaction)
        return state

    def _thread_summaries(self) -> dict[str, dict[str, Any]]:
        summaries: dict[str, dict[str, Any]] = {}
        seen_reply_message: set[str] = set()
        for row in self._all_rows():
            if row.get("kind") != "message":
                continue
            message_id = row.get("message_id")
            thread_ts = row.get("thread_ts")
            if not isinstance(message_id, str) or not message_id:
                continue
            if not isinstance(thread_ts, str) or not thread_ts:
                continue
            if message_id in seen_reply_message:
                continue
            seen_reply_message.add(message_id)
            summary = summaries.setdefault(
                thread_ts,
                {"reply_count": 0, "last_reply_ts": None, "participants": []},
            )
            summary["reply_count"] += 1
            ts = row.get("ts")
            if isinstance(ts, str):
                summary["last_reply_ts"] = ts
            author = row.get("author")
            if isinstance(author, str) and author and author not in summary["participants"]:
                summary["participants"].append(author)
        return summaries

    def enrich(self, row: dict[str, Any]) -> dict[str, Any]:
        return self.enrich_many([row])[0]

    def enrich_many(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        bookmarks = self._bookmark_state()
        reactions = self._reaction_state()
        summaries = self._thread_summaries()
        return [_enrich_row(row, bookmarks, reactions, summaries) for row in rows]

    def read(self, day: date) -> list[dict[str, Any]]:
        return self.enrich_many(_latest_per_id(self._rows(day), kinds=MESSAGE_KINDS))

    def read_all(self) -> list[dict[str, Any]]:
        return self.enrich_many(_latest_per_id(self._all_rows(), kinds=MESSAGE_KINDS))

    def recent(self, limit: int, *, before: datetime | None = None) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        rows = [row for row in _latest_per_id(self._all_rows(), kinds=MESSAGE_KINDS) if not row.get("thread_ts")]
        if before is not None:
            rows = [row for row in rows if _posted_before(row, before)]
        return self.enrich_many(rows[-limit:])

    def latest(self, message_id: str) -> dict[str, Any] | None:
        for day in reversed(self.days()):
            found = None
            for row in self._rows(day):
                if row.get("message_id") == message_id and row.get("kind") in MESSAGE_KINDS:
                    found = row
            if found is not None:
                return self.enrich(found)
        return None

    def thread(self, thread_id: str) -> list[dict[str, Any]]:
        return [
            row
            for row in self.read_all()
            if row.get("message_id") == thread_id or row.get("thread_ts") == thread_id
        ]

    def set_bookmark(self, message_id: str, bookmarked: bool) -> dict[str, Any] | None:
        current = self.latest(message_id)
        if current is None or current.get("thread_ts"):
            return None
        return JsonlMessageStore.append(
            self,
            message_id=message_id,
            author=str(current.get("author") or ""),
            text=str(current.get("text") or ""),
            thread_ts=None,
            kind="bookmark",
            bookmarked=bookmarked,
            extra=_extra_from_row(current),
        )

    def add_reaction(
        self, message_id: str, name: str, *, reacted_by: str | None = None
    ) -> dict[str, Any] | None:
        current = self.latest(message_id)
        if current is None:
            return None
        extra = dict(_extra_from_row(current))
        if reacted_by is not None:
            extra["reacted_by"] = reacted_by
        return JsonlMessageStore.append(
            self,
            message_id=message_id,
            author=str(current.get("author") or ""),
            text=str(current.get("text") or ""),
            thread_ts=current.get("thread_ts"),
            kind="reaction",
            reaction=name,
            extra=extra,
        )

    def bookmarks(self) -> list[dict[str, Any]]:
        state = self._bookmark_state()
        bookmarked_ids = [mid for mid, on in state.items() if on]
        if not bookmarked_ids:
            return []
        rows = [row for row in self.read_all() if row.get("message_id") in bookmarked_ids and not row.get("thread_ts")]
        rows.sort(key=lambda row: row.get("ts") or "", reverse=True)
        return rows


class MemoryPage(NamedTuple):
    rows: list[tuple[int, dict[str, Any]]]
    offset: int
    reset: bool
    missed: int


class MemoryMessageStore(JsonlMessageStore):
    """In-memory append-only store; at most ``_MEMORY_MAX_ROWS`` rows per process."""

    def __init__(self, *, clock: Callable[[], datetime] = _now) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buffer_lock = threading.Lock()
        self._rows_buf: deque[tuple[date, int, dict[str, Any]]] = deque(maxlen=_MEMORY_MAX_ROWS)
        self._base = secrets.randbits(32) << 32
        self._last = self._base

    def _write_row(self, day: date, row: dict[str, Any]) -> None:
        with self._buffer_lock:
            self._last += 1
            seq = self._last
            self._rows_buf.append((day, seq, row))

    def read_after(self, offset: int) -> MemoryPage:
        with self._buffer_lock:
            base = self._base
            last = self._last
            snapshot = list(self._rows_buf)
        reset = not (base <= offset <= last)
        if reset:
            rows = [(seq, row) for _day, seq, row in snapshot]
            return MemoryPage(rows=rows, offset=base, reset=True, missed=0)
        evicted_last = last - len(snapshot)
        missed = max(0, evicted_last - offset)
        rows = [(seq, row) for _day, seq, row in snapshot if seq > offset]
        return MemoryPage(rows=rows, offset=offset, reset=False, missed=missed)

    def read_from(self, day: date, offset: int = 0) -> tuple[list[tuple[int, dict[str, Any]]], int]:
        with self._buffer_lock:
            snapshot = list(self._rows_buf)
            last = self._last
        out: list[tuple[int, dict[str, Any]]] = []
        for row_day, seq, row in snapshot:
            if row_day != day or seq <= offset:
                continue
            out.append((seq, row))
        return out, last

    def days(self) -> list[date]:
        with self._buffer_lock:
            seen = {day for day, _seq, _row in self._rows_buf}
        return sorted(seen)
