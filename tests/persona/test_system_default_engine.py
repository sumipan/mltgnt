"""Tests for mltgnt.persona.schema.system_default_engine and its call sites (#3809)."""
from __future__ import annotations

import logging
import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest
from ghdag.llm import LLMResult

from mltgnt.persona.schema import SYSTEM_DEFAULT_ENGINE, system_default_engine

ENV = "MLTGNT_DEFAULT_ENGINE"
ENGINES = ["claude", "cursor", "codex"]
LOGGER = logging.getLogger("test_system_default_engine")


def _persona_md(name: str, engine: str | None) -> str:
    ops = f"ops:\n  engine: {engine}\n" if engine else ""
    body = textwrap.dedent(f"""\
        ## Basic information

        {name} is a synthetic test persona.

        ## Tone

        Plain.
    """)
    return f"---\npersona:\n  name: {name}\n{ops}---\n\n{body}"


@pytest.fixture
def persona_dir(tmp_path: Path) -> Path:
    d = tmp_path / "agents"
    d.mkdir()
    (d / "persona-noengine.md").write_text(_persona_md("persona-noengine", None), encoding="utf-8")
    (d / "persona-cursor.md").write_text(_persona_md("persona-cursor", "cursor"), encoding="utf-8")
    return d


def _llm_result(body: str = "ok") -> LLMResult:
    return LLMResult(body=body, stdout=body, stderr="", returncode=0)


# ---------------------------------------------------------------------------
# system_default_engine()
# ---------------------------------------------------------------------------


def test_constant_is_unchanged() -> None:
    assert SYSTEM_DEFAULT_ENGINE == "claude"


def test_unset_returns_claude(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV, raising=False)
    assert system_default_engine() == "claude"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", "claude"),
        ("  ", "claude"),
        ("cursor", "cursor"),
        (" codex ", "codex"),
        ("claude", "claude"),
    ],
)
def test_env_values(monkeypatch: pytest.MonkeyPatch, value: str, expected: str) -> None:
    monkeypatch.setenv(ENV, value)
    assert system_default_engine() == expected


@pytest.mark.parametrize("value", ["foo", "Cursor", "gemini"])
def test_invalid_value_raises(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(ENV, value)
    with pytest.raises(ValueError, match=repr(value)):
        system_default_engine()


def test_reads_env_on_every_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "cursor")
    assert system_default_engine() == "cursor"
    monkeypatch.setenv(ENV, "codex")
    assert system_default_engine() == "codex"


# ---------------------------------------------------------------------------
# run_persona_prompt
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("engine", ENGINES)
def test_runner_uses_env_default(
    monkeypatch: pytest.MonkeyPatch, persona_dir: Path, engine: str
) -> None:
    from mltgnt.persona.runner import run_persona_prompt

    monkeypatch.setenv(ENV, engine)
    captured: list[dict] = []

    def fake_call(*_args, **kwargs):
        captured.append(kwargs)
        return _llm_result()

    with patch("mltgnt.bridges.llm_adapter.call_llm", side_effect=fake_call):
        run_persona_prompt("persona-noengine", "hi", persona_dir=persona_dir)
    assert captured[-1]["engine"] == engine


@pytest.mark.parametrize("value", ["foo", "Cursor"])
def test_runner_invalid_env_propagates(
    monkeypatch: pytest.MonkeyPatch, persona_dir: Path, value: str
) -> None:
    from mltgnt.persona.runner import run_persona_prompt

    monkeypatch.setenv(ENV, value)

    def _fail_call(*_args, **_kwargs):
        raise AssertionError("call_llm must not run when env engine is invalid")

    with patch("mltgnt.bridges.llm_adapter.call_llm", new=_fail_call):
        with pytest.raises(ValueError, match=repr(value)):
            run_persona_prompt("persona-noengine", "hi", persona_dir=persona_dir)


@pytest.mark.parametrize("value", ["claude", "foo"])
def test_runner_explicit_engine_wins(
    monkeypatch: pytest.MonkeyPatch, persona_dir: Path, value: str
) -> None:
    from mltgnt.persona.runner import run_persona_prompt

    monkeypatch.setenv(ENV, value)
    captured: list[dict] = []

    def fake_call(*_args, **kwargs):
        captured.append(kwargs)
        return _llm_result()

    with patch("mltgnt.bridges.llm_adapter.call_llm", side_effect=fake_call):
        run_persona_prompt("persona-cursor", "hi", persona_dir=persona_dir)
    assert captured[-1]["engine"] == "cursor"
