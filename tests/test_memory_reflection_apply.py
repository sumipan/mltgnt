"""Behaviour tests for parsing, checking and applying a memory reflection."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from mltgnt.memory.reflection import (
    MANDATORY_BUDGET_BYTES,
    MAX_ACTIVE_REFLECTIONS,
    MAX_ADDS,
    ReflectionAdd,
    ReflectionParseError,
    ReflectionResult,
    apply_reflection,
    check_reflection,
    parse_reflection,
)
from mltgnt.memory.semantic import SemanticStore

T0 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


@pytest.fixture
def store(tmp_path):
    return SemanticStore(
        tmp_path / "persona" / "semantic.jsonl",
        persona_stem="persona",
        commit_debounce_sec=None,
    )


def _add(i=0, kind="fact", content=None, subject="user"):
    return ReflectionAdd(kind=kind, content=content if content is not None else f"item {i}", subject=subject)


def test_parse_reads_object_from_surrounding_text_and_strips():
    text = 'Here:\n{"reflection": "  sum  ", "add": [{"kind": "fact", "content": " c ", "subject": "user"}],' \
           ' "supersede": ["a"], "procedure_notes": [" n ", "  "]}\nbye'
    result = parse_reflection(text)
    assert result.reflection == "sum"
    assert result.add == (ReflectionAdd("fact", "c", "user"),)
    assert result.supersede == ("a",)
    assert result.procedure_notes == ("n",)


@pytest.mark.parametrize(
    "text",
    [
        "no braces here",
        "{not json}",
        "[1, 2]",
        json.dumps({"reflection": 5}),
        json.dumps({"add": ["x"]}),
        json.dumps({"add": {"kind": "fact"}}),
        json.dumps({"supersede": [1]}),
        json.dumps({"supersede": "a"}),
        json.dumps({"procedure_notes": [1]}),
        json.dumps({"procedure_notes": "a"}),
    ],
)
def test_parse_rejects_malformed_output(text):
    with pytest.raises(ReflectionParseError):
        parse_reflection(text)


def test_check_returns_empty_for_valid_result(store):
    e = store.append("fact", "old", "user", "s", ts=T0)
    result = ReflectionResult("r", add=(_add(),), supersede=(e.id,))
    assert check_reflection(result, active=store.active()) == []


def test_check_reports_unknown_supersede_id():
    out = check_reflection(ReflectionResult("r", supersede=("nope",)), active=[])
    assert len(out) == 1 and "nope" in out[0]


def test_check_reports_too_many_adds_but_not_reflection_adds():
    adds = tuple(_add(i) for i in range(MAX_ADDS + 1))
    assert check_reflection(ReflectionResult("r", add=adds), active=[])
    ok = tuple(_add(i) for i in range(MAX_ADDS)) + (_add(kind="reflection", content="copy"),)
    assert check_reflection(ReflectionResult("r", add=ok), active=[]) == []


@pytest.mark.parametrize("add", [_add(content=""), _add(content="  "), _add(kind="bogus")])
def test_check_reports_invalid_adds(add):
    assert check_reflection(ReflectionResult("r", add=(add,)), active=[])


def test_check_reports_mandatory_budget_and_supersede_frees_it(store):
    big = "x" * (MANDATORY_BUDGET_BYTES + 1)
    over = ReflectionResult("r", add=(_add(kind="caveat", content=big),))
    assert any("budget" in v for v in check_reflection(over, active=[]))
    existing = store.append("caveat", big, "user", "s", ts=T0)
    small = ReflectionResult("r", add=(_add(kind="caveat", content="short"),))
    assert any("budget" in v for v in check_reflection(small, active=store.active()))
    freed = ReflectionResult("r", add=small.add, supersede=(existing.id,))
    assert check_reflection(freed, active=store.active()) == []


def test_check_without_limit_skips_limits_but_keeps_validity(store):
    big = "x" * (MANDATORY_BUDGET_BYTES + 1)
    many = tuple(_add(i) for i in range(MAX_ADDS + 1)) + (_add(kind="caveat", content=big),)
    assert check_reflection(ReflectionResult("r", add=many), active=[], enforce_limit=False) == []
    bad = ReflectionResult("r", add=(_add(content=""),), supersede=("nope",))
    assert len(check_reflection(bad, active=[], enforce_limit=False)) == 2


def test_apply_supersedes_listed_active_entries(store):
    old = store.append("fact", "old", "user", "s", ts=T0)
    report = apply_reflection(
        store, ReflectionResult("", supersede=(old.id, "missing")), run_id="r1", ts=T0 + timedelta(hours=1)
    )
    assert report.superseded == [old.id]
    assert report.ignored_supersede == ["missing"]
    assert store.active() == []


def test_apply_truncates_adds_to_limit(store):
    adds = tuple(_add(i) for i in range(MAX_ADDS + 2))
    report = apply_reflection(store, ReflectionResult("", add=adds), run_id="r1", ts=T0)
    assert len(report.added) == MAX_ADDS
    assert report.truncated == 2
    assert len(store.active()) == MAX_ADDS


def test_apply_rejects_reflection_kind_and_invalid_adds(store):
    adds = (_add(kind="reflection", content="copy"), _add(kind="bogus", content="b"), _add(content=""), _add(0))
    report = apply_reflection(store, ReflectionResult("", add=adds), run_id="r1", ts=T0)
    assert ("copy", "reflection_in_add") in report.rejected
    assert ("b", "invalid_kind") in report.rejected
    assert ("", "empty_content") in report.rejected
    assert len(report.added) == 1
    assert [e.content for e in store.active()] == ["item 0"]


def test_apply_stores_reflection_text_with_reflection_kind(store):
    report = apply_reflection(store, ReflectionResult("thoughts"), run_id="r1", ts=T0)
    entry = store.get(report.reflection_id)
    assert (entry.kind, entry.content, entry.source) == ("reflection", "thoughts", "reflection:r1")


def test_apply_keeps_only_newest_active_reflections(store):
    for i in range(MAX_ACTIVE_REFLECTIONS + 1):
        apply_reflection(store, ReflectionResult(f"ref {i}"), run_id=f"r{i}", ts=T0 + timedelta(hours=i))
    active = [e.content for e in store.active() if e.kind == "reflection"]
    assert len(active) == MAX_ACTIVE_REFLECTIONS
    assert "ref 0" not in active
    assert f"ref {MAX_ACTIVE_REFLECTIONS}" in active


def test_apply_same_result_twice_writes_nothing_new(store):
    old = store.append("fact", "old", "user", "s", ts=T0)
    result = ReflectionResult("thoughts", add=(_add(0),), supersede=(old.id,))
    apply_reflection(store, result, run_id="r1", ts=T0 + timedelta(hours=1))
    before = store.entries()
    report = apply_reflection(store, result, run_id="r2", ts=T0 + timedelta(hours=2))
    assert report.added == []
    assert report.rejected == [("item 0", "duplicate")]
    assert report.ignored_supersede == [old.id]
    assert report.reflection_id is None
    assert store.entries() == before
