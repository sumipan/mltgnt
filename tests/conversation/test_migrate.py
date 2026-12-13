"""Conversation store migration (#9898)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mltgnt.config import ConversationConfig
from mltgnt.conversation import configure as conversation_configure
from mltgnt.conversation.migrate import (
    CODE_OUTDATED,
    STORE_MARKER_NAME,
    migrate_stores,
    read_store_version,
    write_store_marker,
)
from mltgnt.exceptions import ConfigError
from mltgnt.interfaces import id_map


def _legacy_hub_name() -> str:
    return "hub.ops-00d2a2b9-f930-47a8"


def _new_hub_name() -> str:
    return id_map.storage_key("hub.ops:00d2a2b9-f930-47a8")


@pytest.fixture
def store_dirs(tmp_path: Path) -> dict[str, Path]:
    queue = tmp_path / "queue"
    sessions = tmp_path / "sessions"
    index = tmp_path / "thread-index"
    queue.mkdir()
    sessions.mkdir()
    index.mkdir()
    return {"queue": queue, "sessions": sessions, "index": index}


def test_migrate_renames_hub_entries_and_writes_markers(store_dirs: dict[str, Path]) -> None:
    """Issue #9898 AC7."""
    hub_session = store_dirs["sessions"] / f"{_legacy_hub_name()}.jsonl"
    hub_session.write_text("{}\n", encoding="utf-8")
    slack_session = store_dirs["sessions"] / "C0123-1796695836.207919.jsonl"
    slack_session.write_text("{}\n", encoding="utf-8")
    hub_queue = store_dirs["queue"] / _legacy_hub_name()
    hub_queue.mkdir()
    slack_queue = store_dirs["queue"] / "C0123-1796695836.207919"
    slack_queue.mkdir()

    report = migrate_stores(
        store_dirs["queue"],
        store_dirs["sessions"],
        store_dirs["index"],
    )
    assert len(report.renames) == 2
    assert not hub_session.exists()
    assert (store_dirs["sessions"] / f"{_new_hub_name()}.jsonl").is_file()
    assert slack_session.is_file()
    assert not hub_queue.exists()
    assert (store_dirs["queue"] / _new_hub_name()).is_dir()
    assert slack_queue.is_dir()
    for directory in store_dirs.values():
        assert read_store_version(directory) == 2
    parent = store_dirs["sessions"].parent
    sessions_backups = list(parent.glob("sessions.bak-v1-*"))
    queue_backups = list(parent.glob("queue.bak-v1-*"))
    assert len(sessions_backups) == 1
    assert len(queue_backups) == 1
    assert not list(parent.glob("thread-index.bak-v1-*"))
    assert (sessions_backups[0] / f"{_legacy_hub_name()}.jsonl").is_file()
    assert (queue_backups[0] / _legacy_hub_name()).is_dir()


def test_migrate_is_idempotent_after_markers_removed(store_dirs: dict[str, Path]) -> None:
    """Issue #9898 AC8."""
    test_migrate_renames_hub_entries_and_writes_markers(store_dirs)
    for directory in store_dirs.values():
        (directory / STORE_MARKER_NAME).unlink()
    report = migrate_stores(
        store_dirs["queue"],
        store_dirs["sessions"],
        store_dirs["index"],
    )
    assert report.renames == []
    assert (store_dirs["sessions"] / f"{_new_hub_name()}.jsonl").is_file()


def test_migrate_dry_run_leaves_data_unchanged(store_dirs: dict[str, Path]) -> None:
    """Issue #9898 AC9."""
    legacy = store_dirs["sessions"] / f"{_legacy_hub_name()}.jsonl"
    legacy.write_text('{"k": 1}\n', encoding="utf-8")
    before = legacy.read_text(encoding="utf-8")
    report = migrate_stores(
        store_dirs["queue"],
        store_dirs["sessions"],
        store_dirs["index"],
        dry_run=True,
    )
    assert len(report.renames) == 1
    assert legacy.read_text(encoding="utf-8") == before
    assert read_store_version(store_dirs["sessions"]) is None
    assert not list(store_dirs["sessions"].parent.glob("*.bak-v1-*"))


def test_configure_errors_when_content_without_marker(tmp_path: Path) -> None:
    """Issue #9898 AC10."""
    config = ConversationConfig(
        queue_dir=tmp_path / "queue",
        sessions_dir=tmp_path / "sessions",
        ledger_dir=tmp_path / "ledger",
        thread_index_dir=tmp_path / "thread-index",
        thread_persona_path=tmp_path / "thread-persona-map.jsonl",
    )
    config.sessions_dir.mkdir(parents=True)
    (config.sessions_dir / "C1-1.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        conversation_configure(config)
    assert excinfo.value.code == CODE_OUTDATED
    assert "mltgnt conversation migrate" in str(excinfo.value)


def test_configure_ignores_ledger_and_seeds_empty_stores(tmp_path: Path) -> None:
    """Issue #9898 AC11."""
    config = ConversationConfig(
        queue_dir=tmp_path / "queue",
        sessions_dir=tmp_path / "sessions",
        ledger_dir=tmp_path / "ledger",
        thread_index_dir=tmp_path / "thread-index",
        thread_persona_path=tmp_path / "thread-persona-map.jsonl",
    )
    config.ledger_dir.mkdir(parents=True)
    (config.ledger_dir / "1eff7b08-56db-4321-a748-79563363c2c7.json").write_text(
        json.dumps({"engine": "x", "session_id": "y"}),
        encoding="utf-8",
    )
    conversation_configure(config)
    for directory in (config.queue_dir, config.sessions_dir, config.thread_index_dir):
        assert read_store_version(directory) == 2
    assert not (config.ledger_dir / STORE_MARKER_NAME).exists()


def test_migrate_aborts_on_unreadable_name(store_dirs: dict[str, Path]) -> None:
    unreadable = store_dirs["sessions"] / "nodash.jsonl"
    unreadable.write_text("{}\n", encoding="utf-8")
    legacy = store_dirs["sessions"] / "hub.ops-a-b.jsonl"
    legacy.write_text("{}\n", encoding="utf-8")
    report = migrate_stores(
        store_dirs["queue"],
        store_dirs["sessions"],
        store_dirs["index"],
    )
    assert "nodash.jsonl" in report.unreadable
    assert unreadable.is_file()
    assert legacy.is_file()
    assert read_store_version(store_dirs["sessions"]) is None


def test_migrate_keeps_underscore_in_legacy_thread(store_dirs: dict[str, Path]) -> None:
    """Legacy keys keep ``_`` as ``_`` (no ``/`` restoration)."""
    legacy = store_dirs["sessions"] / "hub.ops-a-b_c.jsonl"
    legacy.write_text("{}\n", encoding="utf-8")
    report = migrate_stores(
        store_dirs["queue"],
        store_dirs["sessions"],
        store_dirs["index"],
    )
    expected = id_map.storage_key("hub.ops:a-b_c")
    assert report.renames == [("hub.ops-a-b_c.jsonl", f"{expected}.jsonl", "hub.ops:a-b_c")]
    assert (store_dirs["sessions"] / f"{expected}.jsonl").is_file()


def test_migrate_skips_store_already_at_current_version(store_dirs: dict[str, Path]) -> None:
    write_store_marker(store_dirs["sessions"])
    untouched = store_dirs["sessions"] / "nodash.jsonl"
    untouched.write_text("{}\n", encoding="utf-8")
    legacy_queue = store_dirs["queue"] / "hub.ops-a-b"
    legacy_queue.mkdir()
    report = migrate_stores(
        store_dirs["queue"],
        store_dirs["sessions"],
        store_dirs["index"],
    )
    assert report.unreadable == []
    assert untouched.is_file()
    assert (store_dirs["queue"] / id_map.storage_key("hub.ops:a-b")).is_dir()
    for directory in store_dirs.values():
        assert read_store_version(directory) == 2


def test_configure_writes_no_marker_when_any_store_is_outdated(tmp_path: Path) -> None:
    config = ConversationConfig(
        queue_dir=tmp_path / "queue",
        sessions_dir=tmp_path / "sessions",
        ledger_dir=tmp_path / "ledger",
        thread_index_dir=tmp_path / "thread-index",
        thread_persona_path=tmp_path / "thread-persona-map.jsonl",
    )
    config.sessions_dir.mkdir(parents=True)
    (config.sessions_dir / "C1-1.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        conversation_configure(config)
    for directory in (config.queue_dir, config.sessions_dir, config.thread_index_dir):
        assert read_store_version(directory) is None
