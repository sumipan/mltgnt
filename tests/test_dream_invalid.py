"""A dream.json that exists but cannot be read is reported, never overwritten."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory.api import append_memory_entry
from mltgnt.memory.dream import read_dream
from mltgnt.memory.dream.api import DreamInvalidError
from mltgnt.scheduler.actions.dream import run_dream_action
from mltgnt.scheduler.models import ScheduleJob


def _setup(tmp_path):
    persona_dir = tmp_path / "personas" / "alice"
    mem = persona_dir / "memory"
    mem.mkdir(parents=True)
    cfg = MemoryConfig(
        chat_dir=tmp_path, chat_memory_dir=mem, use_dream_summary=True, commit_debounce_sec=None,
    )
    assert append_memory_entry(
        cfg, "alice", "user", "likes tea", at=datetime(2026, 1, 2, tzinfo=UTC), source_tag="test"
    )
    job = ScheduleJob(
        id="d", mode="scheduled", action="memory_dream", notify="silent",
        timezone="UTC", persona="alice",
    )
    return persona_dir, mem, cfg, job


def _run(persona_dir, cfg, job):
    return run_dream_action(job, persona_dir=persona_dir, memory_config=cfg, timezone="UTC")


def test_read_dream_absent_is_none(tmp_path):
    assert read_dream(tmp_path / "p") is None


def test_read_dream_broken_raises(tmp_path):
    (tmp_path / "p" / "memory").mkdir(parents=True)
    path = tmp_path / "p" / "memory" / "dream.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(DreamInvalidError) as info:
        read_dream(tmp_path / "p")
    assert info.value.code == "DREAM_INVALID"
    assert str(path) in str(info.value)
    assert info.value.hint


def test_broken_file_is_kept_and_llm_not_called(tmp_path, monkeypatch):
    persona_dir, mem, cfg, job = _setup(tmp_path)
    path = mem / "dream.json"
    path.write_bytes(b"{broken")
    calls = []
    monkeypatch.setattr(
        "mltgnt.bridges.llm_adapter.call_llm",
        lambda *a, **k: calls.append(1) or SimpleNamespace(body="## A\nb\n", ok=True),
    )
    out = _run(persona_dir, cfg, job)
    assert out.outcome == "failed" and out.code == "DREAM_INVALID"
    assert str(path) in out.detail
    assert path.read_bytes() == b"{broken"
    assert calls == []


def test_engine_failure_reports_code_and_reason(tmp_path, monkeypatch):
    persona_dir, mem, cfg, job = _setup(tmp_path)
    monkeypatch.setattr(
        "mltgnt.bridges.llm_adapter.call_llm",
        lambda *a, **k: SimpleNamespace(
            body="", ok=False, failure_class=None, error=None,
            returncode=7, stderr="\nquota exhausted\nmore",
        ),
    )
    out = _run(persona_dir, cfg, job)
    assert out.outcome == "failed" and out.code == "DREAM_FAILED"
    assert "EXIT_7" in out.detail and "quota exhausted" in out.detail
    assert not (mem / "dream.json").exists()
