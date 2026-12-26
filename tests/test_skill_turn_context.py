"""SKILL.md turn_context: parser and collect_turn_context."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

import mltgnt.skill.turn_context as tcmod
from mltgnt.skill import discover
from mltgnt.skill.models import TurnContext
from mltgnt.skill.turn_context import (
    collect_turn_context,
    parse_turn_context_frontmatter,
)



def _skill(root: Path, name: str, front: str, body: str = "BODY") -> None:
    d = root / "skills" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: d\n{front}---\n{body}\n", encoding="utf-8"
    )


def _script_skill(
    root: Path, name: str, code: str, body: str | None = None, extra: str = ""
) -> None:
    front = "side_effects: {}\nturn_context:\n  run: [python3, scripts/c.py]\n"
    if body:
        front += f"  body: {body}\n"
    _skill(root, name, front + extra)
    script = root / "skills" / name / "scripts" / "c.py"
    script.parent.mkdir(exist_ok=True)
    script.write_text(code + "\n", encoding="utf-8")


def _collect(root: Path, persona=None, env_deny=()) -> str:
    skills = discover(paths=[root / "skills"])
    return collect_turn_context(skills, persona, cwd=root, env_deny=env_deny)


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_parse_absent_and_valid():
    assert parse_turn_context_frontmatter(None) is None
    assert parse_turn_context_frontmatter({"run": ["echo"]}) == TurnContext(("echo",), "never")
    assert parse_turn_context_frontmatter({"body": "always"}) == TurnContext((), "always")


@pytest.mark.parametrize(
    "raw",
    [[], {"run": ["echo"], "x": 1}, {"run": ["echo"], "body": "x"}, {"body": "with_output"}, {}],
)
def test_parse_errors(raw):
    with pytest.raises(ValueError):
        parse_turn_context_frontmatter(raw)


def test_persona_filter_skips_command(tmp_path):
    marker = tmp_path / "marker"
    _script_skill(tmp_path, "a", f"open({str(marker)!r}, 'w'); print(1)")
    assert _collect(tmp_path, ["other"]) == ""
    assert not marker.exists()


def test_body_modes(tmp_path):
    _script_skill(tmp_path, "a", "print('OUT')", "with_output")
    assert _collect(tmp_path) == "BODY\n\nOUT"
    _script_skill(tmp_path, "a", "pass", "with_output")
    assert _collect(tmp_path) == ""
    _skill(tmp_path, "a", "side_effects: {}\nturn_context:\n  body: always\n")
    assert _collect(tmp_path) == "BODY"
    _script_skill(tmp_path, "a", "print('OUT')")
    assert _collect(tmp_path) == "OUT"


def test_name_order(tmp_path):
    _script_skill(tmp_path, "b-skill", "print('B')")
    _script_skill(tmp_path, "a-skill", "print('A')")
    assert _collect(tmp_path) == "A\n\nB"


def test_failures_and_timeout_are_skipped(tmp_path, monkeypatch, caplog):
    _script_skill(tmp_path, "a-bad", "import sys; print('LEAK'); sys.stderr.write('ERRTXT'); sys.exit(1)")
    _script_skill(tmp_path, "b-slow", "import time; print('LEAK'); time.sleep(5)")
    _script_skill(tmp_path, "c-ok", "print('OK')")
    monkeypatch.setattr(tcmod, "TURN_CONTEXT_TIMEOUT_SEC", 0.5)
    with caplog.at_level(logging.WARNING):
        result = _collect(tmp_path)
    assert result == "OK"
    warns = _warnings(caplog)
    assert len(warns) == 2
    assert "a-bad" in warns[0] and "exit code 1" in warns[0]
    assert "b-slow" in warns[1] and "timeout" in warns[1]
    assert not any("ERRTXT" in w or "LEAK" in w for w in warns)


def test_start_failure_with_body_always(tmp_path, caplog):
    _skill(tmp_path, "a", "turn_context:\n  run: [/nonexistent/prog-xyz]\n  body: always\n")
    with caplog.at_level(logging.WARNING):
        assert _collect(tmp_path) == "BODY"
    assert len(_warnings(caplog)) == 1


def test_unset_env_passthrough_skips(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("MLT_TC_UNSET", raising=False)
    _script_skill(tmp_path, "a", "print('X')", extra="env_passthrough: [MLT_TC_UNSET]\n")
    with caplog.at_level(logging.WARNING):
        assert _collect(tmp_path) == ""
    assert len(_warnings(caplog)) == 1


def test_env_deny_and_passthrough(tmp_path, monkeypatch):
    monkeypatch.setenv("MLT_TC_DENIED", "1")
    monkeypatch.setenv("MLT_TC_KEPT", "2")
    code = "import os; print(os.environ.get('MLT_TC_DENIED'), os.environ.get('MLT_TC_KEPT'))"
    _script_skill(tmp_path, "a", code, extra="env_passthrough: [MLT_TC_KEPT]\n")
    assert _collect(tmp_path, env_deny=("MLT_TC_*",)) == "None 2"


_ENV_CODE = (
    "import os; print(os.environ.get('MLTGNT_CONVERSATION_ID'), "
    "os.environ.get('MLTGNT_PERSONA'))"
)


def test_conversation_id_and_persona_in_env_despite_deny(tmp_path, monkeypatch):
    monkeypatch.setenv("MLTGNT_PERSONA", "from-process")
    _script_skill(tmp_path, "a", _ENV_CODE)
    skills = discover(paths=[tmp_path / "skills"])
    for deny in ((), ("MLTGNT_*",), ("*",)):
        out = collect_turn_context(
            skills, None, cwd=tmp_path, env_deny=deny,
            conversation_id="s:t", persona="alpha",
        )
        assert out == "s:t alpha"


def test_env_without_conversation_id_and_persona(tmp_path, monkeypatch):
    monkeypatch.delenv("MLTGNT_CONVERSATION_ID", raising=False)
    monkeypatch.delenv("MLTGNT_PERSONA", raising=False)
    _script_skill(tmp_path, "a", _ENV_CODE)
    assert _collect(tmp_path) == "None None"
