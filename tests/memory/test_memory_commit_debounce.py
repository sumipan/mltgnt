"""tests/memory/test_memory_commit_debounce.py — debounced memory commits.

Uses a throwaway ghdag LocalGitSink repository under tmp_path; no mocks.
"""
from __future__ import annotations

import json
import logging
import subprocess
from datetime import UTC, datetime
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from ghdag.vcs import LocalGitSink

from mltgnt.config import MemoryConfig
from mltgnt.memory import append_memory_entry, memory_file_path
from mltgnt.memory._commit import flush_memory_commits
from mltgnt.memory._format import MemoryEntry, entry_to_json, parse_timestamp, write_store_marker
from mltgnt.memory.dream._format import DreamSection, DreamSummary
from mltgnt.memory.dream.api import write_dream
from mltgnt.memory.reflect_job import load_reflect_state
from mltgnt.scheduler.actions.reflect import run_reflect_action
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.outcome import Outcome

_ALLOW = ("chat/memory/", "chat/dream/")


def _git(work: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(work), *args], check=True, capture_output=True, text=True
    ).stdout


def _count(work: Path) -> int:
    return int(_git(work, "rev-list", "--count", "HEAD").strip())


def _subjects(work: Path, n: int) -> list[str]:
    return _git(work, "log", f"-{n}", "--format=%s").splitlines()


def _setup_sink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    allow_prefixes: tuple[str, ...] = _ALLOW,
    vcs_config: bool = True,
) -> Path:
    sink = LocalGitSink.create(tmp_path, owner="mltgnt", allow_prefixes=list(_ALLOW))
    monkeypatch.chdir(tmp_path)
    if not vcs_config:
        return sink.repo_root
    prefixes = ", ".join(f'"{p}"' for p in allow_prefixes)
    ghdag_dir = tmp_path / ".ghdag"
    ghdag_dir.mkdir(parents=True)
    cfg = ghdag_dir / "vcs.yml"
    cfg.write_text(
        f'audit_path: "{tmp_path / "audit.jsonl"}"\n'
        "sinks:\n"
        "  memory:\n"
        f'    repo_root: "{sink.repo_root}"\n'
        "    branch: main\n"
        "    owner: mltgnt\n"
        f"    allow_prefixes: [{prefixes}]\n"
        "    push: immediate\n",
        encoding="utf-8",
    )
    return sink.repo_root


def _config(work: Path, debounce: float | None) -> MemoryConfig:
    return MemoryConfig(chat_dir=work / "chat", commit_debounce_sec=debounce)


def _append(config: MemoryConfig, persona: str, i: int) -> bool:
    return append_memory_entry(
        config,
        persona,
        "user",
        f"hello {i}",
        f"2026-09-26T00:00:0{i}+09:00",
        source_tag="chat",
    )


def _lines(config: MemoryConfig, persona: str) -> int:
    return len(memory_file_path(config, persona).read_text(encoding="utf-8").splitlines())


def test_m1_three_appends_make_one_commit_on_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _setup_sink(tmp_path, monkeypatch)
    config = _config(work, 300)
    before = _count(work)
    for i in range(3):
        assert _append(config, "p1", i) is True
    assert _count(work) == before
    assert flush_memory_commits() == 1
    assert _count(work) == before + 1
    assert _subjects(work, 1) == ["mltgnt(memory): p1 append"]
    assert "Layer: mltgnt" in _git(work, "log", "-1", "--format=%B")
    assert _lines(config, "p1") == 3


def test_m2_timer_fires_after_debounce(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _setup_sink(tmp_path, monkeypatch)
    config = _config(work, 0.2)
    before = _count(work)

    class SignalTimer:
        def __init__(self, interval: float, function: Callable[[], None]) -> None:
            self.interval = interval
            self.function = function
            self.started = False
            self.cancelled = False

        def start(self) -> None:
            self.started = True
            scheduled.append(self)

        def cancel(self) -> None:
            self.cancelled = True

    scheduled: list[SignalTimer] = []

    monkeypatch.setattr(threading, "Timer", SignalTimer)
    assert _append(config, "p1", 0) is True
    assert len(scheduled) == 1
    assert scheduled[0].started is True
    assert scheduled[0].interval == 0.2
    assert _count(work) == before
    scheduled[0].function()
    assert _count(work) == before + 1


def test_m3_zero_debounce_commits_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _setup_sink(tmp_path, monkeypatch)
    config = _config(work, 0)
    before = _count(work)
    assert _append(config, "p1", 0) is True
    assert _count(work) == before + 1


def test_m4_no_vcs_config_makes_no_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _setup_sink(tmp_path, monkeypatch, vcs_config=False)
    config = _config(work, 300)
    before = _count(work)
    for i in range(3):
        assert _append(config, "p1", i) is True
    flush_memory_commits()
    assert _count(work) == before
    assert _lines(config, "p1") == 3


def test_m5_different_personas_commit_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _setup_sink(tmp_path, monkeypatch)
    config = _config(work, 300)
    before = _count(work)
    assert _append(config, "p1", 0) is True
    assert _append(config, "p2", 1) is True
    assert flush_memory_commits() == 2
    assert _count(work) == before + 2
    assert sorted(_subjects(work, 2)) == ["mltgnt(memory): p1 append", "mltgnt(memory): p2 append"]


def test_m6_commit_failure_is_logged_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    work = _setup_sink(tmp_path, monkeypatch, allow_prefixes=("other/",))
    config = _config(work, 300)
    before = _count(work)
    assert _append(config, "p1", 0) is True
    with caplog.at_level(logging.WARNING, logger="mltgnt.memory._commit"):
        flush_memory_commits()
    assert _lines(config, "p1") == 1
    assert _count(work) == before
    failures = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "memory commit failed" in r.getMessage()
    ]
    assert len(failures) == 1


def _summary(persona: str) -> DreamSummary:
    return DreamSummary(
        persona=persona,
        sections=[DreamSection(category="topics", content="weather", source_entries=1)],
        updated_at="2026-09-26T00:00:00+09:00",
    )


def test_m7_write_dream_commit_once_on_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _setup_sink(tmp_path, monkeypatch)
    before = _count(work)
    write_dream(work / "chat", _summary("p1"), memory_dir_name="dream")
    assert flush_memory_commits() == 1
    assert _count(work) == before + 1
    assert _subjects(work, 1) == ["mltgnt(memory): p1 dream"]


def test_append_with_commit_disabled_schedules_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9218: MemoryConfig(commit_debounce_sec=None) must not schedule commits."""
    work = _setup_sink(tmp_path, monkeypatch)
    config = _config(work, None)
    before = _count(work)
    assert _append(config, "p1", 0) is True
    assert _lines(config, "p1") == 1
    assert flush_memory_commits() == 0
    assert _count(work) == before


_REFLECT_NOW = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)


def _reflect_job() -> ScheduleJob:
    return ScheduleJob.from_dict(
        {
            "id": "reflect-commit",
            "mode": "scheduled",
            "action": "memory_reflect",
            "notify": "silent",
            "every_day_at": "10:00",
            "action_args": {},
        }
    )


def _git_reflect_memory(work: Path) -> tuple[Path, Path]:
    memory_dir = work / "chat" / "memory"
    memory_dir.mkdir(parents=True)
    write_store_marker(memory_dir)
    _git(work, "add", "chat/memory/.memory-format.json")
    _git(work, "commit", "-q", "-m", "seed memory format marker")
    return memory_dir, memory_dir / ".reflect-state.json"


def _write_reflect_episode(memory_dir: Path, stem: str, ts: str, content: str) -> None:
    persona_dir = memory_dir / stem
    persona_dir.mkdir(parents=True, exist_ok=True)
    entry = MemoryEntry(
        ts=parse_timestamp(ts), role="user", content=content, source="chat",
    )
    (persona_dir / "episodes.jsonl").write_text(entry_to_json(entry) + "\n", encoding="utf-8")


def _reflect_llm_reply() -> str:
    return json.dumps(
        {
            "reflection": "noted",
            "add": [{"kind": "fact", "content": "x", "subject": "user"}],
            "supersede": [],
        }
    )


def test_reflect_action_commits_semantic_and_state_on_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9566: memory_reflect schedules semantic and reflect-state commits."""
    work = _setup_sink(tmp_path, monkeypatch)
    memory_dir, state_file = _git_reflect_memory(work)
    (work / "jobs").mkdir(exist_ok=True)
    _write_reflect_episode(memory_dir, "p1", "2026-01-14T11:00:00+09:00", "episode")

    def fake_enqueue(_prompt: str, *_a, **_k) -> Outcome:
        return Outcome.ok(_reflect_llm_reply())

    before = _count(work)
    result = run_reflect_action(
        _reflect_job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=work,
        commit_debounce_sec=300,
        now=_REFLECT_NOW,
        enqueue=fake_enqueue,
    )
    assert result.outcome == "ok"
    assert _count(work) == before
    assert flush_memory_commits() >= 2
    subjects = _subjects(work, _count(work) - before)
    assert "mltgnt(memory): p1 remember" in subjects
    assert "mltgnt(memory): reflect-state reflect" in subjects
    assert load_reflect_state(state_file)
    assert (memory_dir / "p1" / "semantic.jsonl").is_file()


def test_reflect_action_with_commit_disabled_schedules_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9566: commit_debounce_sec=None writes files without scheduling commits."""
    work = _setup_sink(tmp_path, monkeypatch)
    memory_dir, state_file = _git_reflect_memory(work)
    (work / "jobs").mkdir(exist_ok=True)
    _write_reflect_episode(memory_dir, "p1", "2026-01-14T11:00:00+09:00", "episode")

    def fake_enqueue(_prompt: str, *_a, **_k) -> Outcome:
        return Outcome.ok(_reflect_llm_reply())

    before = _count(work)
    result = run_reflect_action(
        _reflect_job(),
        memory_dir=memory_dir,
        persona_dir=tmp_path / "agents",
        repo_root=work,
        commit_debounce_sec=None,
        now=_REFLECT_NOW,
        enqueue=fake_enqueue,
    )
    assert result.outcome == "ok"
    assert state_file.is_file()
    assert (memory_dir / "p1" / "semantic.jsonl").is_file()
    assert flush_memory_commits() == 0
    assert _count(work) == before


def test_write_dream_with_commit_disabled_schedules_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #9218: write_dream(commit_debounce_sec=None) must not schedule commits."""
    work = _setup_sink(tmp_path, monkeypatch)
    persona_dir = work / "chat" / "agents" / "p1"
    persona_dir.mkdir(parents=True)
    before = _count(work)
    write_dream(
        persona_dir,
        _summary("p1"),
        memory_dir_name="dream",
        commit_debounce_sec=None,
    )
    dream_path = persona_dir / "dream" / "dream.json"
    assert dream_path.is_file()
    assert flush_memory_commits() == 0
    assert _count(work) == before
