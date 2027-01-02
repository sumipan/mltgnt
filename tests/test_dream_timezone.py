"""The dream summary follows the scheduler time zone; help and hints name no city."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from mltgnt.cli.main import main
from mltgnt.config import MemoryConfig
from mltgnt.exceptions import ConfigError
from mltgnt.memory.api import append_memory_entry
from mltgnt.memory.dream import read_dream
from mltgnt.memory.dream.synthesizer import Synthesizer
from mltgnt.scheduler import PersonaScheduler


def _entries(tmp_path):
    from mltgnt.memory import parse_jsonl

    cfg = MemoryConfig(chat_dir=tmp_path, chat_memory_dir=tmp_path / "m", commit_debounce_sec=None)
    (tmp_path / "m").mkdir()
    assert append_memory_entry(
        cfg, "alice", "user", "likes tea", at=datetime(2026, 1, 2, tzinfo=UTC), source_tag="test"
    )
    return parse_jsonl(tmp_path / "m" / "alice.jsonl")


def _synth(entries, **kw):
    return Synthesizer.synthesize(
        entries, None, persona="alice", llm_call=lambda p: "## Likes\ntea\n", **kw
    )


def test_scheduler_dream_uses_scheduler_timezone(tmp_path, monkeypatch):
    persona_dir = tmp_path / "personas"
    memory_dir = persona_dir / "alice" / "memory"
    memory_dir.mkdir(parents=True)
    cfg = MemoryConfig(
        chat_dir=tmp_path, chat_memory_dir=memory_dir,
        use_dream_summary=True, commit_debounce_sec=None,
    )
    assert append_memory_entry(
        cfg, "alice", "user", "likes tea", at=datetime(2026, 1, 2, tzinfo=UTC), source_tag="test"
    )
    (tmp_path / "schedule.yaml").write_text(
        "jobs:\n  - id: d\n    mode: scheduled\n    every_day_at: \"09:00\"\n"
        "    action: memory_dream\n    notify: silent\n    persona: alice\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "mltgnt.bridges.llm_adapter.call_llm",
        lambda *a, **k: SimpleNamespace(body="## Likes\ntea\n", ok=True),
    )
    sched = PersonaScheduler(
        None, state_dir=tmp_path / "state", yaml_path=tmp_path / "schedule.yaml",
        timezone="UTC", repo_root=tmp_path, persona_dir=persona_dir, memory_config=cfg,
    )
    sched.reload_jobs()
    out = sched.run_once("d")
    assert out.outcome == "ok", out
    summary = read_dream(persona_dir / "alice")
    assert summary is not None and summary.updated_at.endswith("+00:00")


def test_synthesize_offset_follows_timezone(tmp_path):
    entries = _entries(tmp_path)
    assert _synth(entries, timezone="UTC").updated_at.endswith("+00:00")
    assert _synth(entries, timezone="Etc/GMT-9").updated_at.endswith("+09:00")


def test_synthesize_requires_timezone(tmp_path):
    with pytest.raises(TypeError):
        _synth(_entries(tmp_path))


def _assert_generic(text: str) -> None:
    assert "UTC" in text and "Area/City" in text and "Tokyo" not in text


def test_migrate_help_is_generic(capsys):
    with pytest.raises(SystemExit):
        main(["memory", "migrate", "--help"])
    _assert_generic(capsys.readouterr().out)


def test_migrate_unknown_timezone_hint_is_generic(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["memory", "migrate", "--chat-dir", str(tmp_path), "--timezone", "Not/AZone"])
    _assert_generic(capsys.readouterr().err)


def test_scheduler_invalid_timezone_hint_is_generic(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(
            None, state_dir=tmp_path / "s", yaml_path=tmp_path / "y.yaml",
            timezone="Not/AZone", repo_root=tmp_path, persona_dir=tmp_path,
        )
    _assert_generic(ei.value.hint)
