"""Tests for mltgnt.memory.migrate: moving a store to format version 2 (Issue #9386)."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from mltgnt.config import MemoryConfig
from mltgnt.memory import (
    MemoryRef,
    build_memory_context,
    entry_from_json,
    parse_jsonl,
    read_memory_entries,
    read_memory_tail_text,
)
from mltgnt.memory.migrate import migrate_store
from mltgnt.memory.semantic import SemanticStore

TOKYO = ZoneInfo("Asia/Tokyo")
EXPECTED_TS = "2026-12-10T09:25:00+09:00"


def _v1(timestamp: str, content: str, *, source_tag: str = "[slack]", **extra: object) -> str:
    row: dict[str, object] = {
        "timestamp": timestamp,
        "role": extra.pop("role", "user"),
        "content": content,
        "source_tag": source_tag,
    }
    row.update(extra)
    return json.dumps(row)


def _write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _mixed_store(tmp_path: Path) -> Path:
    store = tmp_path / "memory"
    _write(
        store / "flat.jsonl",
        [
            _v1("2026-12-10 09:25", "minute form"),
            _v1("2026-12-10T09:25:00", "naive iso"),
            _v1("2026-12-10T00:25:00Z", "utc z"),
        ],
    )
    _write(
        store / "alice" / "episodes.jsonl",
        [
            _v1(
                "2026-12-10 09:00",
                "thread one user",
                dedupe_key="slack-direct:C1:T1:M1:user",
                layer="caveat",
            ),
            _v1(
                "2026-12-10 09:01",
                "scheduled run",
                source_tag="[scheduled]",
                dedupe_key="scheduled:job-a:2026-12-10T09:01:00+09:00:user",
            ),
            _v1(
                "2026-12-10 09:02",
                "thread two user",
                dedupe_key="slack-direct:C1:T2:M2:user",
            ),
            _v1(
                "2026-12-10 09:03",
                "patrol post",
                source_tag="patrol",
                role="assistant",
                dedupe_key="patrol:job-p:post-1",
            ),
            _v1(
                "2026-12-10 09:04",
                "thread one assistant",
                role="assistant",
                dedupe_key="slack-direct:C1:T1:M1:assistant",
            ),
        ],
    )
    _write(
        store / "alice" / "episodes" / "2026-01.jsonl",
        [_v1("2026-01-05 08:00", "archived")],
    )
    _write(
        store / "alice" / "semantic.jsonl",
        [
            json.dumps(
                {
                    "id": "m_2026-12-10_0001",
                    "ts": "2026-12-10 09:25",
                    "kind": "fact",
                    "content": "likes tea",
                    "subject": "user",
                    "source": "slack:C1:1",
                    "status": "active",
                }
            )
        ],
    )
    (store / ".reflect-state.json").write_text(
        json.dumps({"alice": {"last_ts": "2026-12-10 09:25", "last_keys": [], "failures": 0}}),
        encoding="utf-8",
    )
    (store / "alice" / "notes.txt").write_text("not memory", encoding="utf-8")
    return store


def test_mixed_store_is_migrated_to_version_2(tmp_path: Path) -> None:
    """Issue #9386: every time form, key kind and bracketed source becomes version 2."""
    store = _mixed_store(tmp_path)

    report = migrate_store(store, TOKYO, dry_run=False, skip_unreadable=False)

    assert not report.stopped
    assert report.backup_dir is not None and report.backup_dir.is_dir()
    assert json.loads((store / ".memory-format.json").read_text(encoding="utf-8")) == {"version": 2}

    flat = [json.loads(line) for line in (store / "flat.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["ts"] for row in flat] == [EXPECTED_TS] * 3
    assert all(row["source"] == "slack" for row in flat)

    for path in (
        store / "flat.jsonl",
        store / "alice" / "episodes.jsonl",
        store / "alice" / "episodes" / "2026-01.jsonl",
    ):
        assert parse_jsonl(path)

    episodes = parse_jsonl(store / "alice" / "episodes.jsonl")
    by_content = {e.content: e for e in episodes}
    assert by_content["thread one user"].ref == MemoryRef(space="C1", thread="T1", message="M1")
    assert by_content["thread one user"].key == "slack-direct:C1:T1:M1:user"
    assert by_content["scheduled run"].ref is None
    assert by_content["scheduled run"].source == "scheduled"
    assert by_content["scheduled run"].key == "scheduled:job-a:2026-12-10T09:01:00+09:00:user"
    assert by_content["patrol post"].ref is None
    assert by_content["patrol post"].source == "patrol"
    assert "layer" not in (store / "alice" / "episodes.jsonl").read_text(encoding="utf-8")

    semantic = SemanticStore(store / "alice" / "semantic.jsonl", persona_stem="alice").entries()
    assert semantic[0].ts == datetime(2026, 12, 10, 9, 25, tzinfo=TOKYO)
    assert semantic[0].id == "m_2026-12-10_0001"

    state = json.loads((store / ".reflect-state.json").read_text(encoding="utf-8"))
    assert state["alice"]["last_ts"] == EXPECTED_TS
    assert (store / "alice" / "notes.txt").read_text(encoding="utf-8") == "not memory"


def test_migrated_store_reads_in_order_with_thread_grouping(tmp_path: Path) -> None:
    """Issue #9386: recent order and slack-direct thread grouping survive the migration."""
    store = _mixed_store(tmp_path)
    migrate_store(store, TOKYO, dry_run=False, skip_unreadable=False)
    cfg = MemoryConfig(chat_dir=tmp_path, chat_memory_dir=store, commit_debounce_sec=None)

    contents = [e.content for e in read_memory_entries(cfg, "alice")]
    assert contents == [
        "thread one user",
        "scheduled run",
        "thread two user",
        "patrol post",
        "thread one assistant",
    ]
    tail = read_memory_tail_text(cfg, "alice", max_bytes=10_000, max_entries=2)
    assert tail.index("patrol post") < tail.index("thread one assistant")

    context = build_memory_context(
        store / "alice",
        persona_stem="alice",
        space_id="C1",
        thread_key="T1",
        thread_tail_entries=10,
    )
    assert "thread one user" in context
    assert "thread one assistant" in context
    assert "thread two user" not in context
    assert "scheduled run" not in context


def test_dry_run_changes_no_file_and_reports_counts(tmp_path: Path) -> None:
    """Issue #9386: dry run writes nothing and reports per-file counts."""
    store = _mixed_store(tmp_path)
    before = _snapshot(tmp_path)

    report = migrate_store(store, TOKYO, dry_run=True, skip_unreadable=False)

    assert _snapshot(tmp_path) == before
    counts = {f.path.relative_to(store).as_posix(): f.migrated for f in report.files}
    assert counts["flat.jsonl"] == 3
    assert counts["alice/episodes.jsonl"] == 5
    assert counts["alice/semantic.jsonl"] == 1
    assert store / "alice" / "notes.txt" in report.ignored


def test_unreadable_lines_stop_the_migration_without_writing(tmp_path: Path) -> None:
    """Issue #9386: bad time or source stops everything and names file, line and reason."""
    store = tmp_path / "memory"
    _write(
        store / "alice.jsonl",
        [
            _v1("2026-12-10 09:25", "ok"),
            _v1("yesterday", "bad time"),
            _v1("2026-12-10 09:26", "bad source", source_tag="slack!"),
        ],
    )
    before = _snapshot(tmp_path)

    report = migrate_store(store, TOKYO, dry_run=False, skip_unreadable=False)

    assert report.stopped
    assert _snapshot(tmp_path) == before
    [file_report] = report.files
    assert file_report.path == store / "alice.jsonl"
    assert [n for n, _ in file_report.unreadable] == [2, 3]
    assert "timestamp" in file_report.unreadable[0][1]
    assert "slack!" in file_report.unreadable[1][1]


def test_skip_unreadable_moves_bad_lines_aside(tmp_path: Path) -> None:
    """Issue #9386: with skip_unreadable the bad lines go to <file>.unreadable.jsonl."""
    store = tmp_path / "memory"
    bad = _v1("yesterday", "bad time")
    _write(store / "alice.jsonl", [_v1("2026-12-10 09:25", "ok"), bad])

    report = migrate_store(store, TOKYO, dry_run=False, skip_unreadable=True)

    assert not report.stopped
    aside = store / "alice.jsonl.unreadable.jsonl"
    assert aside.read_text(encoding="utf-8") == bad + "\n"
    [entry] = parse_jsonl(store / "alice.jsonl")
    assert entry.content == "ok"
    assert entry.ts == datetime(2026, 12, 10, 9, 25, tzinfo=TOKYO)


def test_second_run_on_version_2_store_changes_nothing(tmp_path: Path) -> None:
    """Issue #9386: migrating a version 2 store is a no-op."""
    store = _mixed_store(tmp_path)
    migrate_store(store, TOKYO, dry_run=False, skip_unreadable=False)
    before = _snapshot(tmp_path)
    siblings = sorted(p.name for p in tmp_path.iterdir())

    report = migrate_store(store, TOKYO, dry_run=False, skip_unreadable=False)

    assert report.already_current
    assert _snapshot(tmp_path) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == siblings


def test_migrated_line_matches_new_write_for_dedupe(tmp_path: Path) -> None:
    """Issue #9386: the key is kept so the first write after migration dedupes against it."""
    from mltgnt.memory import append_memory_entry

    store = tmp_path / "memory"
    _write(
        store / "alice.jsonl",
        [_v1("2026-12-10 09:25", "hello", dedupe_key="slack-observe:C1:M1:alice")],
    )
    migrate_store(store, TOKYO, dry_run=False, skip_unreadable=False)
    cfg = MemoryConfig(chat_dir=tmp_path, chat_memory_dir=store, commit_debounce_sec=None)

    assert append_memory_entry(
        cfg,
        "alice",
        "user",
        "hello",
        at=datetime(2026, 12, 10, 9, 30, tzinfo=TOKYO),
        source_tag="slack-observe",
        dedupe_key="slack-observe:C1:M1:alice",
    )
    assert len(read_memory_entries(cfg, "alice")) == 1


def test_version_2_lines_in_unmarked_store_are_kept(tmp_path: Path) -> None:
    """Issue #9386: lines already in version 2 pass through unchanged."""
    line = '{"ts": "2026-12-10T09:25:00+09:00", "role": "user", "content": "x", "source": "slack"}'
    store = tmp_path / "memory"
    _write(store / "alice.jsonl", [line])

    migrate_store(store, TOKYO, dry_run=False, skip_unreadable=False)

    assert (store / "alice.jsonl").read_text(encoding="utf-8") == line + "\n"
    assert entry_from_json(line).source == "slack"
