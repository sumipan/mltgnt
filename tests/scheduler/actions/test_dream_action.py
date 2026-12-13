"""tests/scheduler/actions/test_dream_action.py — memory_dream action tests."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.config import MemoryConfig
from mltgnt.memory._commit import flush_memory_commits
from mltgnt.memory.dream.api import dream_json_path
from mltgnt.scheduler import PersonaScheduler, ScheduleJob
from mltgnt.scheduler.actions.dream import run_dream_action
from mltgnt.skill.outcome import Outcome


def _memory_config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(
        chat_dir=tmp_path,
        use_dream_summary=True,
        dream_model="test-model",
    )


def _dream_job(persona: str = "alice") -> ScheduleJob:
    return ScheduleJob.from_dict({
        "id": "dream_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "memory_dream",
        "notify": "silent",
        "persona": persona,
    })


def _setup_persona_with_jsonl(agents_dir: Path, persona: str) -> Path:
    persona_dir = agents_dir / persona
    memory_dir = persona_dir / "memory"
    memory_dir.mkdir(parents=True)
    (memory_dir / "chat.jsonl").write_text(
        '{"ts":"2026-06-01T10:00:00+09:00","role":"user","content":"hello","source":"chat"}\n',
        encoding="utf-8",
    )
    return persona_dir


def _text_result(body: str):
    """Stand-in for ghdag.llm.LLMResult (only body is read)."""
    return type("R", (), {"body": body, "success": True, "stderr": "", "returncode": 0})()


def test_run_dream_action_llm_failure_returns_false(tmp_path: Path) -> None:
    agents_dir = tmp_path / "agents"
    persona_dir = _setup_persona_with_jsonl(agents_dir, "alice")
    config = _memory_config(tmp_path)
    job = _dream_job()

    with patch("mltgnt.bridges.llm_adapter.call_llm", side_effect=RuntimeError("boom")):
        result = run_dream_action(job, persona_dir=persona_dir, memory_config=config)

    assert result.outcome == "failed"
    assert result.code == "DREAM_FAILED"
    assert "boom" in result.detail


def test_memory_dream_not_registered_when_disabled(tmp_path: Path) -> None:
    config = MemoryConfig(chat_dir=tmp_path, use_dream_summary=False)
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[],
        memory_config=config,
    )
    job = _dream_job()
    with pytest.raises(ValueError):
        sch.execute_action(job)


def test_memory_dream_registered_and_fires(tmp_path: Path) -> None:
    agents_dir = tmp_path / "agents"
    _setup_persona_with_jsonl(agents_dir, "alice")
    config = _memory_config(tmp_path)
    sch = PersonaScheduler(
        slack=None,
        state_dir=tmp_path / "state",
        jobs=[],
        persona_dir=agents_dir,
        memory_config=config,
    )
    job = _dream_job()
    llm_response = _text_result("## Behavior patterns\npattern\n\n## Preferences\npref")

    with patch("mltgnt.bridges.llm_adapter.call_llm", return_value=llm_response):
        result = sch.execute_action(job)

    assert isinstance(result, Outcome)
    assert result.outcome == "ok"
    assert "synthesized" in result.body


def test_persona_scheduler_default_memory_config_unchanged(tmp_path: Path) -> None:
    sch = PersonaScheduler(slack=None, state_dir=tmp_path / "state", jobs=[])
    job = ScheduleJob.from_dict({
        "id": "noop_job",
        "mode": "scheduled",
        "every_day_at": "10:00",
        "action": "noop",
        "notify": "silent",
    })
    result = sch.execute_action(job)
    assert result == Outcome.ok()


def test_dream_without_env_uses_system_default_engine_and_no_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Issue #8544 AC2: unset env and dream fields -> claude engine, no model override."""
    from mltgnt.scheduler.actions.dream import _resolve_dream_llm

    monkeypatch.delenv("MLTGNT_DEFAULT_ENGINE", raising=False)
    config = MemoryConfig(chat_dir=tmp_path)
    assert _resolve_dream_llm(config) == ("claude", "")


def test_dream_uses_host_default_engine_and_engine_default_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Issue #8544 AC1: host default engine and None model for dream synthesis."""
    agents_dir = tmp_path / "agents"
    persona_dir = _setup_persona_with_jsonl(agents_dir, "alice")
    monkeypatch.setenv("MLTGNT_DEFAULT_ENGINE", "cursor")
    config = MemoryConfig(chat_dir=tmp_path, use_dream_summary=True)
    job = _dream_job()
    llm_response = _text_result("## Behavior patterns\npattern\n\n## Preferences\npref")

    with patch("mltgnt.bridges.llm_adapter.call_llm", return_value=llm_response) as mock_call:
        result = run_dream_action(job, persona_dir=persona_dir, memory_config=config)

    assert result.outcome == "ok"
    assert "synthesized" in result.body
    _, kwargs = mock_call.call_args
    assert kwargs.get("engine") == "cursor"
    assert kwargs.get("model") is None


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"dream_engine": " cursor "}, ("cursor", "")),
        ({"dream_engine": "codex"}, ("codex", "")),
        ({"dream_engine": "codex", "dream_model": "X"}, ("codex", "X")),
    ],
)
def test_resolve_dream_llm(
    tmp_path: Path, overrides: dict[str, str], expected: tuple[str, str]
) -> None:
    from mltgnt.scheduler.actions.dream import _resolve_dream_llm

    config = MemoryConfig(chat_dir=tmp_path, **overrides)
    assert _resolve_dream_llm(config) == expected


def test_run_dream_action_with_commit_disabled_schedules_nothing(tmp_path: Path) -> None:
    """Issue #9218: dream action must pass commit_debounce_sec=None to write_dream."""
    agents_dir = tmp_path / "agents"
    persona_dir = _setup_persona_with_jsonl(agents_dir, "alice")
    config = MemoryConfig(
        chat_dir=tmp_path,
        use_dream_summary=True,
        dream_model="test-model",
        commit_debounce_sec=None,
    )
    job = _dream_job()
    llm_response = _text_result("## Behavior patterns\npattern\n\n## Preferences\npref")

    with patch("mltgnt.bridges.llm_adapter.call_llm", return_value=llm_response):
        result = run_dream_action(job, persona_dir=persona_dir, memory_config=config)

    assert result.outcome == "ok"
    assert "synthesized" in result.body
    assert dream_json_path(persona_dir).is_file()
    assert flush_memory_commits() == 0
