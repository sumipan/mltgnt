from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from mltgnt.config import ConversationConfig, MemoryConfig
from mltgnt.exceptions import ConfigError, HubMessageError
from mltgnt.interfaces.events import RunEvent
from mltgnt.interfaces.hub import HubAddress, HubMessage, HubRevision
from mltgnt.interfaces.media import Status
from mltgnt.routing import SpacePersonaEntry


def _event(**kw):
    base = dict(kind="turn", phase="started", run_id="r", conversation_id="c", persona="p", at=datetime(2024, 1, 1))
    base.update(kw)
    return RunEvent(**base)


def _msg(**kw):
    base = dict(
        id="m1", ts=None, room="r1", thread=None, sender=HubAddress("h", "p"), to=None, text="hi",
        attachments=(), hop=0, origin_id=None, kind="message", status=None,
    )
    base.update(kw)
    return HubMessage(**base)


@pytest.mark.parametrize(
    "factory,words",
    [
        (lambda: _event(kind="bogus"), ["llm_job", "scheduled_post", "turn"]),
        (lambda: _event(phase="bogus"), ["started", "finished", "failed"]),
        (lambda: SpacePersonaEntry(name="n", role="bogus", nickname="x"), ["primary", "secondary"]),
    ],
)
def test_config_words_rejected(factory, words):
    with pytest.raises(ConfigError) as exc:
        factory()
    assert exc.value.code == "CONFIG_INVALID"
    for w in words:
        assert w in exc.value.hint


@pytest.mark.parametrize(
    "factory,words",
    [
        (lambda: _msg(kind="bogus"), ["message", "status", "update"]),
        (lambda: _msg(status="bogus"), [m.value for m in Status]),
        (lambda: HubRevision(kind="bogus"), ["status", "update"]),
        (lambda: HubRevision(kind="status", status="bogus"), [m.value for m in Status]),
    ],
)
def test_hub_words_rejected(factory, words):
    with pytest.raises(HubMessageError) as exc:
        factory()
    assert exc.value.code == "HUB_MESSAGE_INVALID"
    for w in words:
        assert w in exc.value.hint


def test_valid_hub_values():
    _msg(status="done")
    _msg(status=None)
    _msg(status=Status.DONE)
    HubRevision(kind="status", status="done")  # type: ignore[arg-type]
    HubRevision(kind="status", status=Status.DONE)
    _event()
    SpacePersonaEntry(name="n", role="primary", nickname="x")


def test_received_status_is_lenient():
    row = _msg(status="done").to_row()
    row["status"] = "from-newer-peer"
    assert HubMessage.from_row(row).status == "from-newer-peer"
    body = _msg().to_post_body()
    body["status"] = "from-newer-peer"
    assert HubMessage.from_post_body(body, room="r1").status == "from-newer-peer"


CONV = ["stale_after_sec", "max_queued", "cleanup_ttl_days", "thread_persona_ttl_days"]
MEM = [
    "inject_max_bytes", "inject_max_entries", "preferences_max_bytes", "lock_timeout_sec",
    "lock_stale_threshold_sec", "raw_days", "mid_weeks", "compact_threshold_bytes",
    "compact_target_bytes", "commit_debounce_sec",
]


def _conv(**kw):
    p = Path("x")
    return ConversationConfig(queue_dir=p, sessions_dir=p, ledger_dir=p, thread_index_dir=p, thread_persona_path=p, **kw)


@pytest.mark.parametrize("cls,field", [(_conv, f) for f in CONV] + [(lambda **kw: MemoryConfig(chat_dir=Path("x"), **kw), f) for f in MEM])
def test_negative_number_rejected(cls, field):
    with pytest.raises(ConfigError) as exc:
        cls(**{field: -1})
    assert field in str(exc.value)
    assert field in exc.value.hint
    assert "0 or a positive number" in exc.value.hint
    assert exc.value.code == "CONFIG_INVALID"


@pytest.mark.parametrize("field", CONV)
def test_conversation_zero_ok(field):
    _conv()
    _conv(**{field: 0})


@pytest.mark.parametrize("field", MEM)
def test_memory_zero_and_none_ok(field):
    MemoryConfig(chat_dir=Path("x"))
    MemoryConfig(chat_dir=Path("x"), **{field: 0})
    if field in ("lock_stale_threshold_sec", "commit_debounce_sec"):
        MemoryConfig(chat_dir=Path("x"), **{field: None})
