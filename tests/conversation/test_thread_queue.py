"""Conversation-id-based thread_queue tests (#3317).

drain only returns TurnInput. It does not dispatch.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from mltgnt.config import ConversationConfig
from mltgnt.config.language import EN, set_language_pack
from mltgnt.interfaces.turn import Attachment


@pytest.fixture
def queue_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "conversation-threads"
    root.mkdir(parents=True)
    config = ConversationConfig(
        queue_dir=root,
        sessions_dir=tmp_path / "sessions",
        ledger_dir=tmp_path / "ledger",
        thread_index_dir=tmp_path / "thread-index",
        thread_persona_path=tmp_path / "thread-persona-map.jsonl",
    )
    import mltgnt.conversation.thread_queue as tq

    monkeypatch.setattr(tq, "THREAD_QUEUE_DIR", root)
    monkeypatch.setattr(tq, "_locks", {})
    monkeypatch.setattr(tq, "_active_config", config)
    monkeypatch.setattr(
        tq,
        "thread_queue_config",
        lambda: {"stale_after_sec": 3600, "max_queued": 20, "cleanup_ttl_days": 14},
    )
    return root


def test_admit_idle_to_running(queue_root: Path):
    from mltgnt.conversation.thread_queue import admit

    result = admit("C1:171.0000", "hello", message_ts="171.0001")
    assert result.proceed is True
    assert result.queued is False
    assert result.status == "accepted"
    state = json.loads((queue_root / "C1-171.0000" / "state.json").read_text(encoding="utf-8"))
    assert state["status"] == "running"


def test_drained_author_is_set_only_for_a_single_author() -> None:
    """Issue #7323: drained_author consistency."""
    from mltgnt.conversation.thread_queue import drained_author

    assert drained_author([]) is None
    assert drained_author([{"user": "alice"}, {"user": "alice"}]) == "alice"
    assert drained_author([{"user": "alice"}, {"user": "bob"}]) is None
    assert drained_author([{"user": "alice"}, {"user": ""}]) is None
    assert drained_author([{"text": "no user key"}]) is None


@pytest.fixture
def restore_language_pack():
    yield
    set_language_pack(EN)


def _cancel_pack():
    return replace(
        EN,
        cancel_words=frozenset({"abort"}),
        composite_header="CUSTOM HEADER: messages arrived while busy.",
        composite_cancel_suffix="CUSTOM SUFFIX: a cancel was requested.",
    )


def test_default_pack_cancel_words_are_en():
    from mltgnt.conversation.thread_queue import _is_cancel_instruction

    assert "cancel" in EN.cancel_words
    for word in EN.cancel_words:
        assert _is_cancel_instruction(word) is True
    assert _is_cancel_instruction("abort") is False


def test_default_pack_admit_marks_cancel_entry(queue_root: Path):
    from mltgnt.conversation.thread_queue import admit

    assert admit("C1:171.0000", "first", message_ts="171.0001").proceed
    assert admit("C1:171.0000", "cancel", message_ts="171.0002").queued
    inbox = list((queue_root / "C1-171.0000" / "inbox").glob("*.json"))
    assert len(inbox) == 1
    payload = json.loads(inbox[0].read_text(encoding="utf-8"))
    assert payload["kind"] == "cancel"


def test_default_pack_composite_instruction_uses_en():
    from mltgnt.conversation.thread_queue import build_composite_instruction

    plain = build_composite_instruction([{"text": "hello", "kind": "message"}])
    assert plain.startswith(EN.composite_header)
    assert "[1] hello" in plain
    assert EN.composite_cancel_suffix not in plain

    with_cancel = build_composite_instruction(
        [{"text": "hello", "kind": "message"}, {"text": "cancel", "kind": "cancel"}]
    )
    assert with_cancel.startswith(EN.composite_header)
    assert with_cancel.endswith(EN.composite_cancel_suffix)


def test_replaced_pack_changes_cancel_words(restore_language_pack):
    from mltgnt.conversation.thread_queue import _is_cancel_instruction

    set_language_pack(_cancel_pack())
    assert _is_cancel_instruction("abort") is True
    assert _is_cancel_instruction("cancel") is False
    assert _is_cancel_instruction("stop") is False


def test_replaced_pack_admit_marks_cancel_entry(queue_root: Path, restore_language_pack):
    from mltgnt.conversation.thread_queue import admit

    set_language_pack(_cancel_pack())
    assert admit("C1:171.0000", "first", message_ts="171.0001").proceed
    assert admit("C1:171.0000", "abort", message_ts="171.0002").queued
    assert admit("C1:171.0000", "cancel", message_ts="171.0003").queued
    inbox = (queue_root / "C1-171.0000" / "inbox").glob("*.json")
    kinds = {
        payload["text"]: payload["kind"]
        for payload in (json.loads(p.read_text(encoding="utf-8")) for p in inbox)
    }
    assert kinds == {"abort": "cancel", "cancel": "message"}


def test_drained_attachments_tolerates_legacy_and_malformed_entries():
    from mltgnt.conversation.thread_queue import drained_attachments

    entries = [
        {"text": "legacy", "kind": "message"},
        {"text": "bad", "attachments": "not-a-list"},
        {"text": "mixed", "attachments": [{"name": ""}, "x", {"name": "ok.png", "uri": 1}]},
    ]
    assert drained_attachments(entries) == (
        Attachment(name="ok.png", content_type=None, uri=None),
    )
    assert drained_attachments([]) == ()


def test_replaced_pack_changes_composite_instruction(restore_language_pack):
    from mltgnt.conversation.thread_queue import build_composite_instruction

    pack = _cancel_pack()
    set_language_pack(pack)
    out = build_composite_instruction(
        [{"text": "hello", "kind": "message"}, {"text": "abort", "kind": "cancel"}]
    )
    assert out.startswith(pack.composite_header)
    assert out.endswith(pack.composite_cancel_suffix)
    assert EN.composite_header not in out
    assert EN.composite_cancel_suffix not in out


@pytest.mark.parametrize("message_ts", ["../state", "a/b", "$abc:server"])
def test_admit_keeps_entry_inside_inbox_for_unsafe_ids(
    queue_root: Path, message_ts: str
) -> None:
    """Issue #9377: inbox filenames must not embed raw declaration IDs."""
    import re

    from mltgnt.conversation.thread_queue import _INBOX_NAME_RE, admit

    conversation_id = "C1:171.0000"
    thread_key = "C1-171.0000"
    state_path = queue_root / thread_key / "state.json"
    inbox_dir = queue_root / thread_key / "inbox"

    assert admit(conversation_id, "first", message_ts="171.0001").proceed
    state_before = state_path.read_text(encoding="utf-8")

    result = admit(
        conversation_id,
        "queued body",
        message_ts=message_ts,
        author="alice",
    )
    assert result.status == "queued"
    assert state_path.read_text(encoding="utf-8") == state_before

    json_files = list(inbox_dir.glob("*.json"))
    assert len(json_files) == 1
    entry_path = json_files[0]
    assert entry_path.parent == inbox_dir
    assert re.fullmatch(_INBOX_NAME_RE, entry_path.name)
    payload = json.loads(entry_path.read_text(encoding="utf-8"))
    assert payload["ts"] == message_ts


def test_finish_turn_returns_entries_in_arrival_order(
    queue_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9377: drain order follows received_at and seq, not filename sort."""
    import mltgnt.conversation.thread_queue as tq
    from mltgnt.conversation.thread_queue import admit, build_composite_instruction, finish_turn

    iso_times = iter(
        [
            "2026-01-01T00:00:00+00:00",
            "2026-01-01T00:00:01+00:00",
            "2026-01-01T00:00:02+00:00",
            "2026-01-01T00:00:03+00:00",
            "2026-01-01T00:00:04+00:00",
        ]
    )
    monkeypatch.setattr(tq, "_utc_now_iso", lambda: next(iso_times))
    monkeypatch.setattr(tq, "is_stale", lambda _state, _sec: False)

    conversation_id = "C1:171.0000"
    ids = ["ff01", "0a02", "7c03"]

    assert admit(conversation_id, "running", message_ts="171.0001").proceed
    for message_id in ids:
        assert admit(
            conversation_id,
            f"msg-{message_id}",
            message_ts=message_id,
        ).status == "queued"

    drained = finish_turn(conversation_id)
    assert drained is not None
    assert [entry["ts"] for entry in drained] == ids

    composite = build_composite_instruction(drained)
    assert composite.index("[1] msg-ff01") < composite.index("[2] msg-0a02")
    assert composite.index("[2] msg-0a02") < composite.index("[3] msg-7c03")


def test_admit_same_id_twice_keeps_one_entry(queue_root: Path) -> None:
    """Issue #9377: duplicate declaration IDs keep the first inbox entry."""
    from mltgnt.conversation.thread_queue import admit

    conversation_id = "C1:171.0000"
    inbox_dir = queue_root / "C1-171.0000" / "inbox"

    assert admit(conversation_id, "first", message_ts="171.0001").proceed
    second = admit(conversation_id, "second", message_ts="dup-id")
    third = admit(conversation_id, "third", message_ts="dup-id")
    assert second.status == "queued"
    assert third.status == "queued"

    json_files = list(inbox_dir.glob("*.json"))
    assert len(json_files) == 1
    payload = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert payload["ts"] == "dup-id"
    assert payload["text"] == "second"


def test_round_trip_admit_then_finish_turn(queue_root: Path) -> None:
    """Issue #9377: OSS_QUALITY §7.3 F3 round-trip through admit and finish_turn."""
    from mltgnt.interfaces import id_map
    from mltgnt.conversation.thread_queue import admit, finish_turn

    conversation_id = "C1:171.0000"
    attachment = Attachment(name="scan.png", content_type="image/png", uri="file:///tmp/x")

    assert admit(conversation_id, "running", message_ts="171.0001").proceed
    assert admit(
        conversation_id,
        "follow-up",
        message_ts="171.0002",
        author="bob",
        attachments=(attachment,),
    ).queued

    drained = finish_turn(conversation_id)
    assert drained is not None
    assert len(drained) == 1
    entry = drained[0]
    assert entry["text"] == "follow-up"
    assert entry["user"] == "bob"
    assert entry["ts"] == "171.0002"
    assert entry["attachments"] == [
        {"name": "scan.png", "content_type": "image/png", "uri": "file:///tmp/x"},
    ]
    inbox_dir = queue_root / id_map.storage_key(conversation_id) / "inbox"
    assert not any(inbox_dir.glob("*.json"))


def test_finish_turn_moves_unreadable_entry_aside_with_warning(
    queue_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #9377: corrupt inbox files move to inbox-rejected with a warning."""
    import logging

    from mltgnt.interfaces import id_map
    from mltgnt.conversation.thread_queue import _inbox_entry_name, finish_turn

    conversation_id = "C1:171.0000"
    thread_key = id_map.storage_key(conversation_id)
    thread_dir = queue_root / thread_key
    inbox_dir = thread_dir / "inbox"
    rejected_dir = thread_dir / "inbox-rejected"
    inbox_dir.mkdir(parents=True)
    thread_dir.joinpath("state.json").write_text(
        json.dumps(
            {
                "status": "running",
                "started_at": "2026-01-01T00:00:00+00:00",
                "current_uuid": None,
            }
        ),
        encoding="utf-8",
    )

    good_name = _inbox_entry_name(1, "good-ts")
    good_path = inbox_dir / good_name
    good_path.write_text(
        json.dumps(
            {
                "kind": "message",
                "ts": "good-ts",
                "seq": 1,
                "text": "readable",
                "user": "alice",
                "received_at": "2026-01-01T00:00:01+00:00",
                "conversation_id": "C1:171.0000",
                "attachments": [],
            }
        ),
        encoding="utf-8",
    )
    bad_name = "000002-0123456789abcdef.json"
    bad_path = inbox_dir / bad_name
    bad_path.write_text("not json", encoding="utf-8")

    caplog.set_level(logging.WARNING)
    drained = finish_turn(conversation_id)
    assert drained is not None
    assert drained[0]["text"] == "readable"
    assert not good_path.exists()
    assert not bad_path.exists()
    assert (rejected_dir / bad_name).is_file()
    warnings = [
        rec.message
        for rec in caplog.records
        if rec.levelname == "WARNING" and "inbox rejected" in rec.message
    ]
    assert len(warnings) == 1
    assert bad_name in warnings[0]


def test_finish_turn_moves_old_name_entry_aside(queue_root: Path) -> None:
    """Issue #9377: legacy filename entries are not returned from finish_turn."""
    from mltgnt.conversation.thread_queue import finish_turn

    conversation_id = "C1:171.0000"
    from mltgnt.interfaces import id_map

    thread_key = id_map.storage_key(conversation_id)
    thread_dir = queue_root / thread_key
    inbox_dir = thread_dir / "inbox"
    rejected_dir = thread_dir / "inbox-rejected"
    inbox_dir.mkdir(parents=True)
    thread_dir.joinpath("state.json").write_text(
        json.dumps(
            {
                "status": "running",
                "started_at": "2026-01-01T00:00:00+00:00",
                "current_uuid": None,
            }
        ),
        encoding="utf-8",
    )
    old_path = inbox_dir / "171.0001.json"
    old_path.write_text(
        json.dumps(
            {
                "kind": "message",
                "ts": "171.0001",
                "text": "legacy",
                "user": "alice",
                "received_at": "2026-01-01T00:00:01+00:00",
                "conversation_id": "C1:171.0000",
                "attachments": [],
            }
        ),
        encoding="utf-8",
    )

    drained = finish_turn(conversation_id)
    assert drained is None
    assert not old_path.exists()
    assert (rejected_dir / "171.0001.json").is_file()


def test_running_conversations_lists_only_running(queue_root: Path) -> None:
    """Issue #9898 AC5."""
    from mltgnt.conversation.thread_queue import admit, running_conversations
    from mltgnt.interfaces import id_map

    running_id = "hub.ops:00d2a2b9-f930-47a8"
    idle_id = "C1:171.0000"
    assert admit(running_id, "first", message_ts="1.0").proceed
    idle_dir = queue_root / id_map.storage_key(idle_id)
    idle_dir.mkdir(parents=True)
    (idle_dir / "state.json").write_text(
        json.dumps({"status": "idle", "started_at": None, "current_uuid": None}),
        encoding="utf-8",
    )
    assert running_conversations() == [running_id]
