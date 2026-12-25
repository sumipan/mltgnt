"""Behaviour tests for migrating a version 1 memory store."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from mltgnt.memory import MemoryRef, SemanticStore, parse_jsonl
from mltgnt.memory.migrate import migrate_store

TZ = ZoneInfo("Asia/Tokyo")


def _v1(ts="2025-03-04 09:30", **over) -> str:
    row = {
        "timestamp": ts,
        "role": "user",
        "content": "hello",
        "source_tag": "[slack]",
        "dedupe_key": "slack-direct:S1:T1:M1:user",
        "layer": "episodic",
    }
    row.update(over)
    return json.dumps(row)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def store(tmp_path: Path) -> Path:
    d = tmp_path / "store"
    d.mkdir()
    return d


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _backups(store: Path) -> list[Path]:
    return sorted(store.parent.glob(store.name + ".bak-v1-*"))


def _run(store: Path, *, dry_run=False, skip_unreadable=False):
    return migrate_store(store, TZ, dry_run=dry_run, skip_unreadable=skip_unreadable)


# 1. episode conversion


def test_episode_line_converts_fields(store):
    f = _write(store / "alice" / "episodes.jsonl", _v1() + "\n")
    _run(store)
    [e] = parse_jsonl(f)
    assert e.ts == datetime(2025, 3, 4, 9, 30, tzinfo=TZ)
    assert e.source == "slack"
    assert e.key == "slack-direct:S1:T1:M1:user"
    assert e.ref == MemoryRef(space="S1", thread="T1", message="M1")
    assert (e.role, e.content) == ("user", "hello")


def test_episode_naive_iso_timestamp_taken_in_tz(store):
    f = _write(store / "alice.jsonl", _v1(ts="2025-03-04T09:30:15") + "\n")
    _run(store)
    assert parse_jsonl(f)[0].ts == datetime(2025, 3, 4, 9, 30, 15, tzinfo=TZ)


def test_episode_aware_timestamp_keeps_instant(store):
    f = _write(store / "alice" / "episodes" / "2025-03.jsonl", _v1(ts="2025-03-04T00:00:00Z") + "\n")
    _run(store)
    assert parse_jsonl(f)[0].ts == datetime(2025, 3, 4, 0, 0, tzinfo=timezone.utc)


def test_episode_key_without_direct_prefix_has_no_ref(store):
    f = _write(store / "alice.jsonl", _v1(dedupe_key="other:S1:T1:M1:user") + "\n")
    _run(store)
    [e] = parse_jsonl(f)
    assert e.ref is None
    assert e.key == "other:S1:T1:M1:user"


def test_episode_already_version2_line_unchanged(store):
    f = _write(store / "alice.jsonl", _v1() + "\n")
    _run(store)
    converted = f.read_bytes()
    # bob holds only a version 2 line, so a fresh store with it changes nothing
    other = store.parent / "other"
    g = _write(other / "bob.jsonl", converted.decode())
    r = _run(other)
    assert g.read_bytes() == converted
    assert r.stopped is False
    assert r.unreadable_count == 0
    assert r.files[0].migrated == 1
    assert r.backup_dir is not None


# 2. semantic


def test_semantic_line_converts(store):
    row = {"id": "a1", "ts": "2025-03-04 09:30", "kind": "fact", "content": "likes tea",
           "subject": "user", "source": "slack"}
    f = _write(store / "alice" / "semantic.jsonl", json.dumps(row) + "\n")
    _run(store)
    [e] = SemanticStore(f, persona_stem="alice", commit_debounce_sec=None).entries()
    assert (e.id, e.kind, e.content, e.subject, e.source) == ("a1", "fact", "likes tea", "user", "slack")
    assert e.ts == datetime(2025, 3, 4, 9, 30, tzinfo=TZ)


# 3. reflection state


@pytest.mark.parametrize("rel", [".reflect-state.json", "alice/.reflect-state.json"])
def test_reflect_state_last_ts_rewritten(store, rel):
    f = _write(store / rel, json.dumps({"alice": {"last_ts": "2025-03-04T09:30:00", "count": 3}}))
    _run(store)
    row = json.loads(f.read_text())["alice"]
    assert datetime.fromisoformat(row["last_ts"]) == datetime(2025, 3, 4, 9, 30, tzinfo=TZ)
    assert datetime.fromisoformat(row["last_ts"]).tzinfo is not None
    assert row["count"] == 3


# 4. already current


def test_second_run_is_already_current_and_changes_nothing(store):
    _write(store / "alice.jsonl", _v1() + "\n")
    _write(store / "alice" / "notes.txt", "memo")
    first = _run(store)
    assert not first.already_current
    before = _snapshot(store)
    second = _run(store)
    assert second.already_current is True
    assert _snapshot(store) == before
    assert len(_backups(store)) == 1


# 5. dry run


def test_dry_run_writes_nothing_and_counts(store):
    _write(store / "alice.jsonl", _v1() + "\n" + _v1(ts="2025-03-05 10:00") + "\n")
    _write(store / "alice" / "semantic.jsonl",
           json.dumps({"id": "a", "ts": "2025-03-04 09:30", "kind": "k", "content": "c",
                       "subject": "s", "source": "slack"}) + "\n")
    before = _snapshot(store)
    r = _run(store, dry_run=True)
    assert _snapshot(store) == before
    assert _backups(store) == []
    assert r.backup_dir is None
    assert sorted(f.migrated for f in r.files) == [1, 2]
    assert _run(store, dry_run=True).already_current is False


# 6. unreadable lines


BAD_LINES = {
    "invalid-json": "{not json",
    "unknown-field": _v1(extra="x"),
    "bad-source-tag": _v1(source_tag="Slack!"),
    "bad-timestamp": _v1(ts="yesterday"),
}


@pytest.mark.parametrize("bad", BAD_LINES.values(), ids=BAD_LINES.keys())
def test_unreadable_line_stops_without_skip(store, bad):
    f = _write(store / "alice.jsonl", _v1() + "\n" + bad + "\n")
    before = _snapshot(store)
    r = _run(store)
    assert r.stopped is True
    assert _snapshot(store) == before
    assert _backups(store) == []
    assert r.backup_dir is None
    [fr] = r.files
    assert [n for n, _ in fr.unreadable] == [2]
    assert f.read_text().splitlines()[1] == bad
    assert _run(store).already_current is False


@pytest.mark.parametrize("bad", BAD_LINES.values(), ids=BAD_LINES.keys())
def test_unreadable_line_moved_aside_with_skip(store, bad):
    f = _write(store / "alice.jsonl", _v1() + "\n" + bad + "\n")
    r = _run(store, skip_unreadable=True)
    assert r.stopped is False
    assert r.unreadable_count == 1
    aside = store / "alice.jsonl.unreadable.jsonl"
    assert aside.read_text().splitlines() == [bad]
    [e] = parse_jsonl(f)
    assert e.ts == datetime(2025, 3, 4, 9, 30, tzinfo=TZ)
    assert r.backup_dir is not None


def test_reflect_state_unreadable_row_stops_then_is_skipped(store):
    good = {"last_ts": "2025-03-04T09:30:00"}
    f = _write(store / ".reflect-state.json",
               json.dumps({"alice": good, "bob": {"last_ts": "never"}}))
    before = _snapshot(store)
    r = _run(store)
    assert r.stopped is True
    assert _snapshot(store) == before
    assert [n for n, _ in r.files[0].unreadable] == [2]

    r = _run(store, skip_unreadable=True)
    assert r.unreadable_count == 1
    assert list(json.loads(f.read_text())) == ["alice"]
    aside = (store / ".reflect-state.json.unreadable.jsonl").read_text().splitlines()
    assert json.loads(aside[0]) == {"bob": {"last_ts": "never"}}


# 7. backup and marker


def test_backup_holds_original_bytes(store):
    _write(store / "alice.jsonl", _v1() + "\n")
    _write(store / "alice" / "notes.txt", "memo")
    _write(store / ".reflect-state.json", json.dumps({"alice": {"last_ts": "2025-03-04 09:30"}}))
    before = _snapshot(store)
    r = _run(store)
    assert r.backup_dir is not None
    assert r.backup_dir.parent == store.parent
    assert r.backup_dir.is_dir()
    assert _snapshot(r.backup_dir) == before
    assert _snapshot(store)["alice.jsonl"] != before["alice.jsonl"]
    assert _snapshot(store)["alice/notes.txt"] == b"memo"


# 8. rendering


def test_render_lists_files_ignored_and_unreadable(store):
    _write(store / "alice" / "episodes.jsonl", _v1() + "\n" + _v1() + "\n" + "{bad\n")
    _write(store / "alice" / "semantic.jsonl", "")
    _write(store / "alice" / "notes.txt", "memo")
    r = _run(store)
    out = r.render()
    ep = next(l for l in out.splitlines() if "episodes.jsonl" in l)
    assert str(Path("alice") / "episodes.jsonl") in ep
    assert r.files[0].kind in ep
    assert "2" in ep and "1" in ep
    sem = next(l for l in out.splitlines() if "semantic.jsonl" in l)
    assert next(f.kind for f in r.files if f.path.name == "semantic.jsonl") in sem
    assert str(Path("alice") / "notes.txt") in out
    assert "3" in out  # unreadable line number


def test_render_when_already_current_mentions_nothing_to_do(store):
    _write(store / "alice.jsonl", _v1() + "\n")
    _run(store)
    out = _run(store).render()
    assert str(store) in out
    assert "alice.jsonl" not in out


def test_render_after_completed_run_names_backup(store):
    _write(store / "alice.jsonl", _v1() + "\n")
    r = _run(store)
    assert str(r.backup_dir) in r.render()
