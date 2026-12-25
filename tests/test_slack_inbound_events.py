"""Slack event dict conversion."""

from __future__ import annotations

import pytest

from mltgnt.media.slack.inbound import files_to_attachments, to_media_event, to_media_reaction


def ev(**kw):
    base = {"type": "message", "channel": "C1", "ts": "1.5", "user": "U1", "text": "<@UBOT> hi "}
    base.update(kw)
    return base


# --- to_media_event ---


def test_mentions_stripped_for_app_mention():
    assert to_media_event(ev(type="app_mention")).text == "hi"


def test_mentions_kept_for_other_types():
    assert to_media_event(ev()).text == "<@UBOT> hi"


def test_strip_override():
    assert to_media_event(ev(), strip_bot_mentions=True).text == "hi"
    assert to_media_event(ev(type="app_mention"), strip_bot_mentions=False).text == "<@UBOT> hi"


def test_text_override():
    assert to_media_event(ev(), text_override=" other ").text == "other"


@pytest.mark.parametrize(
    "extra,expected",
    [({"bot_id": "B1"}, True), ({"subtype": "bot_message"}, True), ({}, False)],
)
def test_from_bot(extra, expected):
    assert to_media_event(ev(**extra)).from_bot is expected


def test_conversation_id_uses_thread_or_own_ts():
    own = to_media_event(ev())
    threaded = to_media_event(ev(thread_ts="0.1"))
    assert own.conversation_id != threaded.conversation_id
    assert own.conversation_id.endswith("1.5")
    assert threaded.conversation_id.endswith("0.1")


def test_message_id_and_fields():
    e = to_media_event(ev())
    assert e.message_id == "C1:1.5"
    assert e.space_id == "C1"
    assert e.author == "U1"


def test_message_id_empty_when_missing_parts():
    assert to_media_event(ev(ts="")).message_id == ""
    assert to_media_event({"ts": "1.5", "text": "x"}).message_id == ""


def test_event_attachments():
    e = to_media_event(ev(files=[{"name": "a.txt", "url_private": "http://u"}]))
    assert [a.name for a in e.attachments] == ["a.txt"]


# --- to_media_reaction ---


def rx(**kw):
    base = {
        "type": "reaction_added",
        "user": "U1",
        "reaction": "eyes",
        "item": {"type": "message", "channel": "C1", "ts": "2.5"},
    }
    base.update(kw)
    return base


def test_reaction_converted():
    r = to_media_reaction(rx(), bot_user_id="UBOT")
    assert r is not None
    assert (r.space_id, r.message_id, r.name, r.author) == ("C1", "C1:2.5", "eyes", "U1")
    assert r.from_bot is False


def test_reaction_from_bot():
    assert to_media_reaction(rx(user="UBOT"), bot_user_id="UBOT").from_bot is True
    assert to_media_reaction(rx(user="UBOT")).from_bot is False


def test_reaction_non_message_item():
    assert to_media_reaction(rx(item={"type": "file", "channel": "C1", "ts": "1"})) is None
    assert to_media_reaction(rx(item="x")) is None
    assert to_media_reaction({"user": "U1", "reaction": "x"}) is None


@pytest.mark.parametrize("key", ["user", "reaction"])
@pytest.mark.parametrize("value", [None, "", 5])
def test_reaction_bad_top_level(key, value):
    assert to_media_reaction(rx(**{key: value})) is None


@pytest.mark.parametrize("key", ["channel", "ts"])
@pytest.mark.parametrize("value", [None, "", 5, "__missing__"])
def test_reaction_bad_item(key, value):
    item = {"type": "message", "channel": "C1", "ts": "2.5"}
    if value == "__missing__":
        del item[key]
    else:
        item[key] = value
    assert to_media_reaction(rx(item=item)) is None


# --- files_to_attachments ---


def test_files_fallbacks():
    out = files_to_attachments(
        [
            {"name": "n", "mimetype": "text/plain", "url_private_download": "d", "url_private": "p"},
            {"id": "F1", "url_private": "p"},
            {},
        ]
    )
    assert [(a.name, a.content_type, a.uri) for a in out] == [
        ("n", "text/plain", "d"),
        ("F1", None, "p"),
        ("file", None, None),
    ]


def test_files_skips_non_dicts_and_non_list():
    assert [a.name for a in files_to_attachments(["x", None, {"name": "ok"}])] == ["ok"]
    assert files_to_attachments(None) == ()
    assert files_to_attachments({"name": "a"}) == ()
    assert files_to_attachments(("a",)) == ()
