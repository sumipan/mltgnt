"""Thread reply recording into the patrol inbox."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from mltgnt.interfaces import id_map
from mltgnt.media import MediaEvent, record_thread_replies
from mltgnt.patrol.replies import PatrolReply, read_replies

SINCE = date(2000, 1, 1)


def _event(
    *,
    thread: str = "T1",
    native: str = "M2",
    space: str = "sp",
    msg_space: str | None = None,
    conversation_id: str | None = None,
    message_id: str | None = None,
    from_bot: bool = False,
    raw: Any = None,
) -> MediaEvent:
    return MediaEvent(
        space_id=space,
        conversation_id=id_map.to_conversation_id(space, thread) if conversation_id is None else conversation_id,
        message_id=id_map.to_message_id(msg_space or space, native) if message_id is None else message_id,
        author="u",
        text="hello",
        from_bot=from_bot,
        raw=raw,
    )


def _rows(inbox: Path) -> list[PatrolReply]:
    return read_replies(inbox, {}, since=SINCE)[0]


def test_human_thread_reply_is_recorded(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    assert record_thread_replies(inbox)(_event(raw={"ts": "1700000000.5"})) is False
    rows = _rows(inbox)
    assert [(r.space, r.thread, r.text) for r in rows] == [("sp", "T1", "hello")]
    assert rows[0].at == datetime.fromtimestamp(1700000000.5, tz=UTC)


@pytest.mark.parametrize(
    "event",
    [
        _event(native="T1"),
        _event(from_bot=True),
        _event(conversation_id=""),
        _event(message_id=""),
        _event(conversation_id="malformed"),
        _event(message_id="malformed"),
        _event(msg_space="other"),
        _event(space="other", msg_space="sp", conversation_id=id_map.to_conversation_id("sp", "T1")),
    ],
    ids=["first-message", "bot", "empty-conv", "empty-msg", "bad-conv", "bad-msg", "msg-space", "event-space"],
)
def test_non_reply_events_add_no_row(tmp_path: Path, event: MediaEvent) -> None:
    inbox = tmp_path / "inbox"
    assert record_thread_replies(inbox)(event) is False
    assert _rows(inbox) == []


@pytest.mark.parametrize("raw", [None, "text", {}, {"ts": None}, {"ts": "abc"}, {"ts": "nan"}, {"ts": 1e300}])
def test_missing_or_bad_ts_uses_current_time(tmp_path: Path, raw: Any) -> None:
    inbox = tmp_path / "inbox"
    before = datetime.now(UTC)
    record_thread_replies(inbox)(_event(raw=raw))
    after = datetime.now(UTC)
    rows = _rows(inbox)
    assert len(rows) == 1
    assert before <= rows[0].at <= after
