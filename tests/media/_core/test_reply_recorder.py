"""record_thread_replies inbound hook (#10179 sub1)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from mltgnt.media._core.reply_recorder import record_thread_replies
from mltgnt.media._core.types import MediaEvent
from mltgnt.media.slack import inbound as slack_inbound

DAY_TS = "1710000000.0"


def _slack_thread_reply(text: str = "reply") -> MediaEvent:
    event = {
        "type": "message",
        "channel": "C1",
        "user": "U1",
        "text": text,
        "ts": "1710000001.0",
        "thread_ts": DAY_TS,
    }
    return slack_inbound.to_media_event(event)


def test_non_thread_human_messages_are_ignored(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    hook = record_thread_replies(inbox)

    slack_root = slack_inbound.to_media_event(
        {"type": "message", "channel": "C1", "user": "U1", "text": "hi", "ts": DAY_TS}
    )
    webchat_root = MediaEvent(
        space_id="room1",
        conversation_id="room1:msg-root",
        message_id="room1:msg-root",
        author="user",
        text="hi",
        raw={"text": "hi"},
    )

    assert hook(slack_root) is False
    assert hook(webchat_root) is False
    assert list(inbox.glob("*.jsonl")) == []


def test_bot_messages_are_not_recorded(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    hook = record_thread_replies(inbox)
    bot = slack_inbound.to_media_event(
        {
            "type": "message",
            "channel": "C1",
            "bot_id": "B1",
            "text": "bot says",
            "ts": "1710000002.0",
            "thread_ts": DAY_TS,
        }
    )

    assert hook(bot) is False
    assert list(inbox.glob("*.jsonl")) == []


def test_thread_reply_is_appended_under_inbox_dir_only(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    hook = record_thread_replies(inbox)
    event = _slack_thread_reply("please ack")

    assert hook(event) is False

    files = list(inbox.glob("*.jsonl"))
    assert len(files) == 1
    row = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
    assert row["space"] == "C1"
    assert row["thread"] == DAY_TS
    assert row["text"] == "please ack"
    parsed = datetime.fromisoformat(row["at"])
    assert parsed.tzinfo is not None


def test_malformed_ids_are_ignored(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    hook = record_thread_replies(inbox)
    broken = MediaEvent(
        space_id="C1",
        conversation_id="",
        message_id="",
        author="U1",
        text="x",
        attachments=(),
        raw={"ts": DAY_TS},
    )

    assert hook(broken) is False
    assert list(inbox.glob("*.jsonl")) == []


def test_webchat_thread_reply_without_ts_is_recorded(tmp_path: Path) -> None:
    inbox = tmp_path / "inbox"
    hook = record_thread_replies(inbox)
    reply = MediaEvent(
        space_id="room1",
        conversation_id="room1:msg-root",
        message_id="room1:msg-2",
        author="user",
        text="ack",
        raw={"text": "ack", "thread_ts": "msg-root"},
    )

    assert hook(reply) is False

    files = list(inbox.glob("*.jsonl"))
    assert len(files) == 1
    row = json.loads(files[0].read_text(encoding="utf-8").splitlines()[0])
    assert row["space"] == "room1"
    assert row["thread"] == "msg-root"
    assert datetime.fromisoformat(row["at"]).tzinfo is not None
