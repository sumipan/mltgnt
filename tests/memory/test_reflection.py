"""Tests for mltgnt.memory.reflection (Issue #4037)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.memory.reflection import (
    MAX_ADDS,
    ReflectionAdd,
    ReflectionParseError,
    ReflectionResult,
    apply_reflection,
    check_reflection,
    parse_reflection,
)
from mltgnt.memory.semantic import SemanticStore

TS = datetime(2026, 9, 26, 3, 0, tzinfo=timezone(timedelta(hours=9)))


def _store(tmp_path: Path) -> SemanticStore:
    return SemanticStore(tmp_path / "p" / "semantic.jsonl", persona_stem="p")


@pytest.mark.parametrize(
    "text",
    [
        "not json at all",
        "{broken",
        "[1, 2]",
        '{"reflection": 1}',
        '{"add": "x"}',
        '{"supersede": [1]}',
    ],
)
def test_parse_reflection_rejects_malformed(text: str) -> None:
    with pytest.raises(ReflectionParseError):
        parse_reflection(text)


def test_apply_truncates_adds_to_max(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Issue #10207 AC8."""
    store = _store(tmp_path)
    adds = tuple(ReflectionAdd(kind="fact", content=f"fact {i}", subject="user") for i in range(7))
    with caplog.at_level(logging.WARNING, logger="mltgnt.memory.reflection"):
        report = apply_reflection(store, ReflectionResult(reflection="", add=adds), run_id="r1", ts=TS)
    assert len(report.added) == 5
    assert report.truncated == 2
    assert [e.content for e in store.active()] == [f"fact {i}" for i in range(5)]
    assert all(e.source == "reflection:r1" for e in store.active())
    assert any("reduce" in r.getMessage().lower() and str(MAX_ADDS) in r.getMessage() for r in caplog.records)


def test_apply_validates_and_dedupes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.append("fact", "likes tea", "user", "s", ts=TS)
    adds = (
        ReflectionAdd(kind="fact", content="Likes tea", subject="user"),
        ReflectionAdd(kind="unknown", content="x", subject="user"),
        ReflectionAdd(kind="fact", content="y", subject="team"),
        ReflectionAdd(kind="self", content="i ramble", subject="self"),
    )
    report = apply_reflection(store, ReflectionResult(reflection="", add=adds), run_id="r1", ts=TS)
    assert report.rejected == [("Likes tea", "duplicate"), ("x", "invalid_kind"), ("y", "invalid_subject")]
    assert len(report.added) == 1


def test_check_reflection_reports_violations(tmp_path: Path) -> None:
    """Issue #9562: invalid add kinds and supersede ids are reported."""
    store = _store(tmp_path)
    store.append("fact", "seed", "user", "s", ts=TS)
    bad = ReflectionResult(
        reflection="",
        add=(ReflectionAdd(kind="unknown", content="x", subject="user"),),
        supersede=("m_missing",),
    )
    violations = check_reflection(bad, active=list(store.active()))
    assert any("invalid_kind" in v for v in violations)
    assert any("m_missing" in v for v in violations)

    ok = ReflectionResult(
        reflection="fine",
        add=(ReflectionAdd(kind="fact", content="new", subject="user"),),
        supersede=(),
    )
    assert check_reflection(ok, active=list(store.active())) == []


def test_apply_supersede_and_reflection(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    store = _store(tmp_path)
    old = store.append("fact", "lives in paris", "user", "s", ts=TS)
    gone = store.append("fact", "old", "user", "s", ts=TS)
    store.supersede(gone.id)
    result = ReflectionResult(
        reflection="user moved",
        add=(ReflectionAdd(kind="fact", content="lives in lyon", subject="user"),),
        supersede=(old.id, gone.id, "m_missing"),
    )
    with caplog.at_level(logging.DEBUG, logger="mltgnt.memory.reflection"):
        report = apply_reflection(store, result, run_id="r2", ts=TS)
    assert report.superseded == [old.id]
    assert report.ignored_supersede == [gone.id, "m_missing"]
    assert sum("ignoring supersede" in r.getMessage() for r in caplog.records) == 2
    assert report.reflection_id is not None
    reflection = store.get(report.reflection_id)
    assert reflection is not None
    assert (reflection.kind, reflection.subject, reflection.content) == ("reflection", "self", "user moved")
    assert {e.content for e in store.active()} == {"lives in lyon", "user moved"}


def test_apply_reflection_copy_in_add_is_rejected_before_the_limit(tmp_path: Path) -> None:
    """Issue #9873 AC2: reflection-kind adds are dropped before the add cap."""
    store = _store(tmp_path)
    copy_text = "nightly summary in add"
    adds = (
        ReflectionAdd(kind="reflection", content=copy_text, subject="bad-subject"),
        *(
            ReflectionAdd(kind="fact", content=f"keep-{i}", subject="user")
            for i in range(5)
        ),
    )
    result = ReflectionResult(reflection="real reflection body", add=adds, supersede=())
    assert check_reflection(result, active=[]) == []

    report = apply_reflection(store, result, run_id="r3", ts=TS)
    assert len(report.added) == 5
    assert report.truncated == 0
    assert report.rejected == [(copy_text, "reflection_in_add")]
    reflections = [e for e in store.active() if e.kind == "reflection"]
    assert len(reflections) == 1
    assert reflections[0].content == "real reflection body"


def test_procedure_notes_parse_apply_and_reject_invalid(tmp_path: Path) -> None:
    """Issue #10147 AC5: procedure_notes are parsed but not stored in semantic memory."""
    notes = ("restart svc before db", "roll back cfg first")
    parsed = parse_reflection(
        json.dumps(
            {
                "reflection": "",
                "add": [{"kind": "fact", "content": "stable", "subject": "user"}],
                "supersede": [],
                "procedure_notes": list(notes),
            }
        )
    )
    assert parsed.procedure_notes == notes
    store = _store(tmp_path)
    before = len(store.active())
    report = apply_reflection(store, parsed, run_id="r4", ts=TS)
    assert len(report.added) == 1
    assert len(store.active()) == before + 1

    empty = parse_reflection(
        json.dumps({"reflection": "", "add": [], "supersede": []})
    )
    assert empty.procedure_notes == ()

    with pytest.raises(ReflectionParseError, match="procedure_notes"):
        parse_reflection(
            json.dumps(
                {
                    "reflection": "",
                    "add": [],
                    "supersede": [],
                    "procedure_notes": "x",
                }
            )
        )
