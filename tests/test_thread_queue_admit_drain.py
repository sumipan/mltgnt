"""Behaviour tests for admission and draining in ``thread_queue``."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mltgnt.config import ConversationConfig
from mltgnt.config.language import get_language_pack
from mltgnt.conversation import thread_queue as tq
from mltgnt.interfaces.id_map import storage_key
from mltgnt.interfaces.turn import Attachment

CID = "space:thread"
MAX_QUEUED = 2


@pytest.fixture
def queue_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import mltgnt.conversation as conv
    from mltgnt.conversation import (
        session_compact,
        session_store,
        thread_index,
        thread_persona_store,
    )

    for mod in (conv, tq, session_store, thread_index, thread_persona_store, session_compact):
        monkeypatch.setattr(mod, "_active_config", getattr(mod, "_active_config"))
    monkeypatch.setattr(
        thread_persona_store,
        "_store_path_override",
        thread_persona_store._store_path_override,
    )
    conv.configure(
        ConversationConfig(
            queue_dir=tmp_path / "queue",
            sessions_dir=tmp_path / "sessions",
            ledger_dir=tmp_path / "ledger",
            thread_index_dir=tmp_path / "thread_index",
            thread_persona_path=tmp_path / "thread_persona.jsonl",
            max_queued=MAX_QUEUED,
        )
    )
    return tmp_path / "queue"


def _dir(queue_dir: Path, cid: str = CID) -> Path:
    return queue_dir / storage_key(cid)


def _iso(delta: timedelta) -> str:
    return (datetime.now(UTC) + delta).isoformat()


def _write_state(queue_dir: Path, status: str, started_at: str | None, cid: str = CID) -> None:
    d = _dir(queue_dir, cid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "state.json").write_text(
        json.dumps({"status": status, "started_at": started_at, "current_uuid": None}),
        encoding="utf-8",
    )


def _write_entry(queue_dir: Path, name: str, **fields: object) -> Path:
    inbox = _dir(queue_dir) / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    path = inbox / name
    path.write_text(json.dumps(fields), encoding="utf-8")
    return path


def _entry(seq: int, text: str, received: timedelta, **extra: object) -> dict:
    return {
        "kind": "message",
        "ts": f"ts-{seq}",
        "seq": seq,
        "text": text,
        "received_at": _iso(received),
        **extra,
    }


def _put(queue_dir: Path, entry: dict) -> Path:
    return _write_entry(queue_dir, tq._inbox_entry_name(entry["seq"], entry["ts"]), **entry)


def _inbox_files(queue_dir: Path) -> list[Path]:
    return list((_dir(queue_dir) / "inbox").glob("*.json"))


# --- admission ---------------------------------------------------------


def test_admit_accepts_when_idle_then_queues_while_running(queue_dir: Path) -> None:
    first = tq.admit(CID, "one", message_ts="t1")
    second = tq.admit(CID, "two", message_ts="t2")

    assert (first.status, first.proceed, first.queued) == ("accepted", True, False)
    assert (second.status, second.proceed, second.queued) == ("queued", False, True)
    assert tq.read_state(CID)["status"] == "running"


def test_admit_rejects_when_queue_is_full(queue_dir: Path) -> None:
    tq.admit(CID, "run", message_ts="t0")
    for i in range(MAX_QUEUED):
        assert tq.admit(CID, f"m{i}", message_ts=f"t{i + 1}").status == "queued"

    result = tq.admit(CID, "extra", message_ts="tx")

    assert (result.status, result.proceed, result.queued) == ("rejected", False, False)
    assert len(_inbox_files(queue_dir)) == MAX_QUEUED


def test_admit_same_message_ts_is_not_queued_twice(queue_dir: Path) -> None:
    tq.admit(CID, "run", message_ts="t0")
    tq.admit(CID, "one", message_ts="t1")

    again = tq.admit(CID, "one", message_ts="t1")

    assert again.status == "queued"
    assert len(_inbox_files(queue_dir)) == 1


def test_admit_marks_cancel_words_as_cancel_kind(queue_dir: Path) -> None:
    word = sorted(get_language_pack().cancel_words)[0]
    tq.admit(CID, "run", message_ts="t0")
    tq.admit(CID, word, message_ts="t1")
    tq.admit(CID, "plain text", message_ts="t2")

    entries = tq.finish_turn(CID)

    assert [e["kind"] for e in entries] == ["cancel", "message"]


# --- drain order and composite -----------------------------------------


def test_finish_turn_returns_entries_sorted_by_received_at(queue_dir: Path) -> None:
    _write_state(queue_dir, "running", _iso(timedelta()))
    # File-name order (seq) is opposite to received_at order.
    _put(queue_dir, _entry(1, "late", timedelta(seconds=-10)))
    _put(queue_dir, _entry(2, "early", timedelta(seconds=-100)))
    _put(queue_dir, _entry(3, "middle", timedelta(seconds=-50)))

    entries = tq.finish_turn(CID)

    assert [e["text"] for e in entries] == ["early", "middle", "late"]
    assert tq.read_state(CID)["status"] == "running"
    assert _inbox_files(queue_dir) == []


def test_finish_turn_with_nothing_waiting_goes_idle(queue_dir: Path) -> None:
    tq.admit(CID, "run", message_ts="t0")

    assert tq.finish_turn(CID) is None
    assert tq.read_state(CID)["status"] == "idle"


def test_composite_lists_texts_in_order_with_header(queue_dir: Path) -> None:
    pack = get_language_pack()
    entries = [
        {"kind": "message", "text": "first"},
        {"kind": "message", "text": "second"},
    ]

    lines = tq.build_composite_instruction(entries).split("\n")

    assert lines[0] == pack.composite_header
    assert lines[2:] == ["[1] first", "[2] second"]
    assert pack.composite_cancel_suffix not in lines


def test_composite_counts_attachments_for_entry_that_has_them() -> None:
    entries = [
        {"text": "plain"},
        {"text": "with files", "attachments": [{"name": "a.png"}, {"name": "b.png"}]},
    ]

    lines = tq.build_composite_instruction(entries).split("\n")

    assert lines[2] == "[1] plain"
    assert lines[3].startswith("[2] with files")
    assert "2" in lines[3][len("[2] with files"):]


def test_composite_appends_cancel_suffix_only_for_cancel_request() -> None:
    suffix = get_language_pack().composite_cancel_suffix
    entries = [{"kind": "message", "text": "a"}, {"kind": "cancel", "text": "stop"}]

    text = tq.build_composite_instruction(entries)

    assert text.endswith(suffix)
    assert suffix not in tq.build_composite_instruction(entries[:1])


# --- attachments -------------------------------------------------------


def test_drained_attachments_keeps_entry_order() -> None:
    entries = [
        {"attachments": [{"name": "a", "content_type": "text/plain", "uri": "file:///a"}]},
        {"attachments": [{"name": "b"}, {"name": "c"}]},
    ]

    result = tq.drained_attachments(entries)

    assert result == (
        Attachment(name="a", content_type="text/plain", uri="file:///a"),
        Attachment(name="b", content_type=None, uri=None),
        Attachment(name="c", content_type=None, uri=None),
    )


def test_drained_attachments_skips_malformed_items() -> None:
    entries = [
        {"attachments": "not-a-list"},
        {"attachments": None},
        {"text": "no attachments key"},
        {
            "attachments": [
                "string-item",
                {"name": ""},
                {"name": "   "},
                {"content_type": "text/plain"},
                {"name": "ok"},
            ]
        },
    ]

    assert tq.drained_attachments(entries) == (Attachment(name="ok", content_type=None, uri=None),)


def test_drained_attachments_drops_non_string_content_type_and_uri() -> None:
    entries = [{"attachments": [{"name": "x", "content_type": 5, "uri": ["u"]}]}]

    assert tq.drained_attachments(entries) == (Attachment(name="x", content_type=None, uri=None),)


# --- author ------------------------------------------------------------


def test_drained_author_returns_common_author() -> None:
    assert tq.drained_author([{"user": "U1"}, {"user": "U1"}]) == "U1"


@pytest.mark.parametrize(
    "entries",
    [
        [],
        [{"user": "U1"}, {"user": "U2"}],
        [{"user": "U1"}, {}],
        [{"user": "U1"}, {"user": ""}],
        [{"user": None}],
    ],
)
def test_drained_author_is_none_when_ambiguous_or_missing(entries: list[dict]) -> None:
    assert tq.drained_author(entries) is None


# --- broken inbox files ------------------------------------------------


def test_finish_turn_moves_broken_files_aside_and_returns_readable(queue_dir: Path) -> None:
    _write_state(queue_dir, "running", _iso(timedelta()))
    _put(queue_dir, _entry(1, "good", timedelta(seconds=-5)))
    bad_json = _write_entry(queue_dir, "000002-0123456789abcdef.json")
    bad_json.write_text("{not json", encoding="utf-8")
    missing = _write_entry(queue_dir, "000003-0123456789abcdef.json", text="no fields")

    entries = tq.finish_turn(CID)

    assert [e["text"] for e in entries] == ["good"]
    rejected = _dir(queue_dir) / "inbox-rejected"
    assert sorted(p.name for p in rejected.iterdir()) == sorted([bad_json.name, missing.name])
    assert _inbox_files(queue_dir) == []


def test_finish_turn_with_only_broken_files_moves_them_and_goes_idle(queue_dir: Path) -> None:
    _write_state(queue_dir, "running", _iso(timedelta()))
    broken = _write_entry(queue_dir, "000001-0123456789abcdef.json", text="x")
    wrong_name = _write_entry(queue_dir, "weird.json", **_entry(1, "t", timedelta()))

    assert tq.finish_turn(CID) is None

    rejected = _dir(queue_dir) / "inbox-rejected"
    assert sorted(p.name for p in rejected.iterdir()) == sorted([broken.name, wrong_name.name])
    assert tq.read_state(CID)["status"] == "idle"


# --- stale state -------------------------------------------------------


def test_is_stale_for_old_or_unparseable_running_state() -> None:
    old = {"status": "running", "started_at": _iso(timedelta(seconds=-100))}
    garbage = {"status": "running", "started_at": "not-a-date"}

    assert tq.is_stale(old, 10) is True
    assert tq.is_stale(garbage, 10) is True


def test_is_stale_false_for_recent_or_idle_state() -> None:
    recent = {"status": "running", "started_at": _iso(timedelta(seconds=-1))}
    idle = {"status": "idle", "started_at": _iso(timedelta(seconds=-1000))}

    assert tq.is_stale(recent, 3600) is False
    assert tq.is_stale(idle, 10) is False


def test_admit_accepts_over_stale_running_state(queue_dir: Path) -> None:
    _write_state(queue_dir, "running", _iso(timedelta(days=-2)))

    result = tq.admit(CID, "hello", message_ts="t1")

    assert result.status == "accepted"
    assert tq.read_state(CID)["status"] == "running"


# --- running list ------------------------------------------------------


def test_running_conversations_lists_only_running_ones(queue_dir: Path) -> None:
    other = "space:other"
    _write_state(queue_dir, "running", _iso(timedelta()))
    _write_state(queue_dir, "idle", None, cid=other)
    nodash = queue_dir / "nodash"
    nodash.mkdir(parents=True)
    (nodash / "state.json").write_text(json.dumps({"status": "running"}), encoding="utf-8")

    assert tq.running_conversations() == [CID]


# --- broken state and undeletable inbox files --------------------------


def _write_raw_state(queue_dir: Path, text: str, age: timedelta) -> Path:
    d = _dir(queue_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "state.json"
    path.write_text(text, encoding="utf-8")
    when = (datetime.now(UTC) - age).timestamp()
    os.utime(path, (when, when))
    return path


BROKEN_STATES = [
    pytest.param("{not json", id="bad-json"),
    pytest.param("[1, 2]", id="json-list"),
    pytest.param(json.dumps({"status": "weird"}), id="unknown-status"),
]


def test_read_state_missing_file_is_idle(queue_dir: Path) -> None:
    assert tq.read_state(CID)["status"] == "idle"


@pytest.mark.parametrize("text", BROKEN_STATES)
def test_admit_queues_on_recent_broken_state_and_warns_with_path(
    queue_dir: Path, text: str, caplog: pytest.LogCaptureFixture
) -> None:
    path = _write_raw_state(queue_dir, text, timedelta(seconds=5))

    with caplog.at_level("WARNING"):
        result = tq.admit(CID, "hello", message_ts="t1")

    assert result.status == "queued"
    assert str(path) in caplog.text
    assert CID in tq.running_conversations()


@pytest.mark.parametrize("text", BROKEN_STATES)
def test_admit_accepts_on_old_broken_state(queue_dir: Path, text: str) -> None:
    _write_raw_state(queue_dir, text, timedelta(days=2))

    result = tq.admit(CID, "hello", message_ts="t1")

    assert result.status == "accepted"
    assert tq.read_state(CID)["status"] == "running"


def test_finish_turn_returns_undeletable_entry_only_once(
    queue_dir: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _write_state(queue_dir, "running", _iso(timedelta()))
    _put(queue_dir, _entry(1, "stuck", timedelta(seconds=-5)))
    real_unlink = Path.unlink

    def deny(self: Path, *args: object, **kwargs: object) -> None:
        if self.parent.name == "inbox":
            raise PermissionError("denied")
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", deny)
    with caplog.at_level("WARNING"):
        first = tq.finish_turn(CID)
    second = tq.finish_turn(CID)

    assert first is not None and [e["text"] for e in first] == ["stuck"]
    assert "denied" in caplog.text
    assert second is None
