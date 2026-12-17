"""Patrol reply inbox (#10179 sub1)."""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, UTC
from pathlib import Path

import pytest

from mltgnt.patrol.replies import PatrolReply, append_reply, drop_before, read_replies

DAY = date(2026, 3, 1)
AT1 = datetime(2026, 3, 1, 10, 0, tzinfo=UTC)
AT2 = datetime(2026, 3, 1, 11, 0, tzinfo=UTC)


def _reply(space: str, thread: str, text: str, at: datetime) -> PatrolReply:
    return PatrolReply(space=space, thread=thread, text=text, at=at)


def test_read_replies_returns_incremental_rows_and_offsets(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    append_reply(inbox, _reply("C1", "1.0", "a", AT1))
    append_reply(inbox, _reply("C1", "1.0", "b", AT2))
    since = date(2026, 2, 28)

    first, offsets = read_replies(inbox, {}, since)
    assert [r.text for r in first] == ["a", "b"]
    path = inbox / "2026-03-01.jsonl"
    assert offsets == {path.name: path.stat().st_size}

    second, offsets2 = read_replies(inbox, offsets, since)
    assert second == []
    assert offsets2 == offsets


def test_read_replies_stops_before_incomplete_line(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir(parents=True)
    path = inbox / "2026-03-01.jsonl"
    complete = json.dumps({"space": "C1", "thread": "1.0", "text": "ok", "at": AT1.isoformat()})
    path.write_text(complete + "\n" + complete[:10], encoding="utf-8")

    rows, offsets = read_replies(inbox, {}, DAY)
    assert len(rows) == 1
    assert offsets[path.name] == len((complete + "\n").encode("utf-8"))


def test_read_replies_broken_row_warning_omits_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#10217 AC4: skip unreadable inbox row without logging reply text."""
    inbox = tmp_path / "inbox"
    inbox.mkdir(parents=True)
    path = inbox / "2026-03-01.jsonl"
    path.write_text(
        '{"space": "s", "thread": "t", "text": "private reply"}\n',
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="mltgnt.patrol.replies"):
        rows, _ = read_replies(inbox, {}, DAY)

    assert rows == []
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    msg = warnings[0].getMessage()
    assert "private reply" not in msg


def test_drop_before_removes_only_older_day_files(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    inbox.mkdir(parents=True)
    old = inbox / "2026-02-28.jsonl"
    keep = inbox / "2026-03-01.jsonl"
    other = inbox / "notes.txt"
    old.write_text("x\n", encoding="utf-8")
    keep.write_text("y\n", encoding="utf-8")
    other.write_text("z\n", encoding="utf-8")

    drop_before(inbox, DAY)

    assert not old.is_file()
    assert keep.is_file()
    assert other.is_file()
