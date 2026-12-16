"""Tests for mltgnt.persona.runner — LLM calls via ghdag.llm.call()."""
from __future__ import annotations

import textwrap
from pathlib import Path
from unittest.mock import patch

import pytest
from ghdag.llm import LLMResult


PERSONA_CONTENT = textwrap.dedent("""\
    ---
    persona:
      name: persona-a
    ops:
      engine: claude
      model: claude-sonnet-4-6
    ---

    ## Basic information

    persona-a is a multi-legged tank-type AI robot from GHS.

    ## Values

    Curious.

    ## Reaction patterns

    Answers questions.

    ## Tone

    Friendly.

    ## Output format

    Be concise.
""")


@pytest.fixture
def persona_dir(tmp_path: Path) -> Path:
    d = tmp_path / "agents"
    d.mkdir()
    (d / "persona-a.md").write_text(PERSONA_CONTENT, encoding="utf-8")
    return d


def _make_llm_result(
    ok: bool = True,
    stdout: str = "response",
    stderr: str = "",
) -> LLMResult:
    return LLMResult(
        body=stdout,
        stdout=stdout,
        stderr=stderr,
        returncode=0 if ok else 1,
    )


def test_runner_uses_ghdag_llm(persona_dir: Path) -> None:
    """run_persona_prompt must call ghdag.llm.call(), not subprocess."""
    from mltgnt.persona.runner import run_persona_prompt

    with patch(
        "mltgnt.bridges.llm_adapter.call_llm",
        return_value=_make_llm_result(stdout="test response"),
    ):
        result = run_persona_prompt("persona-a", "hello", persona_dir=persona_dir)

    assert result == "test response"


def test_runner_passes_engine_and_model(persona_dir: Path) -> None:
    """engine / model must be passed correctly to ghdag.llm.call."""
    from mltgnt.persona.runner import run_persona_prompt

    captured: list[dict] = []

    def fake_call(*_args, **kwargs):
        captured.append(kwargs)
        return _make_llm_result()

    with patch("mltgnt.bridges.llm_adapter.call_llm", side_effect=fake_call):
        run_persona_prompt("persona-a", "test", persona_dir=persona_dir)

    assert captured[-1].get("engine") == "claude"
    assert captured[-1].get("model") == "claude-sonnet-4-6"


def test_runner_passes_timeout(persona_dir: Path) -> None:
    """timeout must be passed to ghdag.llm.call."""
    from mltgnt.persona.runner import run_persona_prompt

    captured: list[dict] = []

    def fake_call(*_args, **kwargs):
        captured.append(kwargs)
        return _make_llm_result()

    with patch("mltgnt.bridges.llm_adapter.call_llm", side_effect=fake_call):
        run_persona_prompt("persona-a", "test", persona_dir=persona_dir, timeout=30)

    assert captured[-1].get("timeout") == 30


def test_runner_ok_false_returns_error_string(persona_dir: Path) -> None:
    """When ghdag.llm.call returns ok=False, return an error string."""
    from mltgnt.persona.runner import run_persona_prompt

    with patch(
        "mltgnt.bridges.llm_adapter.call_llm",
        return_value=_make_llm_result(ok=False, stderr="engine error"),
    ):
        result = run_persona_prompt("persona-a", "test", persona_dir=persona_dir)

    assert "error" in result


def test_runner_exception_returns_error_string(persona_dir: Path) -> None:
    """When ghdag.llm.call raises, return an error string."""
    from mltgnt.persona.runner import run_persona_prompt

    with patch("mltgnt.bridges.llm_adapter.call_llm", side_effect=RuntimeError("connection refused")):
        result = run_persona_prompt("persona-a", "test", persona_dir=persona_dir)

    assert "exec failed" in result


def test_run_persona_prompt_rejects_audit_writer_kwarg(persona_dir: Path) -> None:
    """audit_writer keyword argument must raise TypeError."""
    from mltgnt.persona.runner import run_persona_prompt

    def audit_writer() -> None:
        raise AssertionError("audit_writer must not be called")

    with patch(
        "mltgnt.bridges.llm_adapter.call_llm",
        return_value=_make_llm_result(ok=True, stdout="ok"),
    ):
        with pytest.raises(TypeError):
            run_persona_prompt(
                "persona-a",
                "hello",
                persona_dir=persona_dir,
                audit_writer=audit_writer,
            )
