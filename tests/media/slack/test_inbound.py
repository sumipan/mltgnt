"""mltgnt.media.slack.inbound (#4029)."""

from __future__ import annotations

from mltgnt.interfaces.turn import Attachment
from mltgnt.media.slack import inbound


def test_app_mention_strips_bot_mention() -> None:
    event = {"type": "app_mention", "channel": "C1", "user": "U9", "text": "<@U123> hello", "ts": "1.1"}
    got = inbound.to_media_event(event)
    assert got.text == "hello"
    assert got.space_id == "C1"
    assert got.conversation_id == "C1:1.1"
    assert got.message_id == "C1:1.1"
    assert got.author == "U9"
    assert got.attachments == ()
    assert got.raw is event


def test_plain_message_keeps_mentions_unless_asked() -> None:
    event = {"type": "message", "channel": "C1", "text": " hi <@U1> ", "ts": "2.2", "thread_ts": "1.1"}
    assert inbound.to_media_event(event).text == "hi <@U1>"
    assert inbound.to_media_event(event, strip_bot_mentions=True).text == "hi"
    assert inbound.to_media_event(event).conversation_id == "C1:1.1"


def test_message_id_without_channel_is_empty() -> None:
    """Issue #9899 AC9."""
    got = inbound.to_media_event({"ts": "5.5"})
    assert got.message_id == ""


def test_text_override_and_missing_fields() -> None:
    got = inbound.to_media_event({}, text_override="<@U1> x")
    assert got.text == "<@U1> x"
    assert got.conversation_id == ""
    assert got.space_id == ""



def test_files_to_attachments_edge_cases() -> None:
    files = [
        "junk",
        {"id": "F2", "url_private": "https://files.example.test/F2"},
        {},
    ]
    assert inbound.files_to_attachments(files) == (
        Attachment(name="F2", content_type=None, uri="https://files.example.test/F2"),
        Attachment(name="file", content_type=None, uri=None),
    )
    assert inbound.files_to_attachments(None) == ()


def test_to_media_event_marks_bot_messages() -> None:
    """Issue #10179: bot_id or bot_message subtype sets from_bot."""
    bot_id_event = {
        "type": "message",
        "channel": "C1",
        "bot_id": "B99",
        "text": "automated",
        "ts": "9.9",
    }
    assert inbound.to_media_event(bot_id_event).from_bot is True

    subtype_event = {
        "type": "message",
        "subtype": "bot_message",
        "channel": "C1",
        "text": "automated",
        "ts": "9.8",
    }
    assert inbound.to_media_event(subtype_event).from_bot is True

    user_event = {
        "type": "message",
        "channel": "C1",
        "user": "U1",
        "text": "human",
        "ts": "9.7",
    }
    assert inbound.to_media_event(user_event).from_bot is False


def test_strip_mentions_and_thread_ts() -> None:
    assert inbound.strip_mentions("<@U1><@U2> go") == "go"
    assert inbound.strip_mentions("") == ""
    assert inbound.thread_ts_from_event({"ts": "1.0"}) == "1.0"
    assert inbound.thread_ts_from_event({"ts": "1.0", "thread_ts": "0.5"}) == "0.5"
    assert inbound.thread_ts_from_event({}) == ""
