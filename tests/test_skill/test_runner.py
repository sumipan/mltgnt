"""
tests/test_skill/test_runner.py — unit tests for runner.run.

Design: Issue #124 §8 AC-4, AC-5, Issue #1384 U6
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from mltgnt.interfaces.types import ChatInput
from mltgnt.persona import load_persona
from mltgnt.persona.loader import Persona
from mltgnt.skill.models import ProducesSpec, SkillFile, SkillMeta, SkillRunResult
from mltgnt.skill.runner import has_arguments_placeholder, run


def _make_skill(
    body: str,
    model: str | None = None,
    name: str = "review",
    *,
    skill_io: str = "legacy",
    produces: ProducesSpec | None = None,
) -> SkillFile:
    meta = SkillMeta(
        name=name,
        description="test",
        argument_hint="",
        model=model,
        path=Path("/fake/skills/review/SKILL.md"),
        skill_io=skill_io,
        produces=produces,
    )
    return SkillFile(meta=meta, body=body)


_PERSONA_MD = textwrap.dedent("""\
    ---
    persona:
      name: persona-a
    ops:
      engine: claude
    ---

    ## Basic information

    Test persona.

    ## Values

    Values.

    ## Reaction patterns

    Patterns.

    ## Tone

    Tone.

    ## Output format

    Format.
""")


@pytest.fixture
def persona(tmp_path: Path) -> Persona:
    agents = tmp_path / "agents"
    agents.mkdir()
    (agents / "persona-a.md").write_text(_PERSONA_MD, encoding="utf-8")
    return load_persona("persona-a", persona_dir=agents)


def _make_chat_input(model: str | None = "default-model") -> ChatInput:
    return ChatInput(
        source="test",
        session_key="session-1",
        messages=[{"role": "user", "content": "hello"}],
        model=model,
    )


def test_has_arguments_placeholder() -> None:
    """Issue #9958 AC3."""
    assert has_arguments_placeholder("in: $ARGUMENTS.") is True
    assert has_arguments_placeholder("$0 then $ARGUMENTS") is True
    assert has_arguments_placeholder("see $ARGUMENTS_FILE") is False
    assert has_arguments_placeholder("no args") is False


class TestRunVariableSubstitution:
    def test_arguments_and_positional(self, persona: Persona) -> None:
        """AC-4-1: $ARGUMENTS, $0, $1 substitution"""
        skill = _make_skill("file=$0 mode=$1 all=$ARGUMENTS")
        result = run(skill, persona, "notes/2026-04-17.md critique", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "notes/2026-04-17.md critique" in sys_content  # $ARGUMENTS
        assert "file=notes/2026-04-17.md" in sys_content       # $0
        assert "mode=critique" in sys_content                  # $1

    def test_empty_arguments(self, persona: Persona) -> None:
        """AC-4-2: empty args → $ARGUMENTS → "", $0 → """
        skill = _make_skill("args=[$ARGUMENTS] pos=[$0]")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "args=[]" in sys_content
        assert "pos=[]" in sys_content

    def test_persona_substitution(self, persona: Persona) -> None:
        """AC-4-3: $PERSONA → persona name"""
        skill = _make_skill("persona=$PERSONA")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "persona=persona-a" in sys_content

    def test_skill_dir_substitution(self, persona: Persona) -> None:
        """AC-4-4: $SKILL_DIR → parent directory of SKILL.md"""
        skill = _make_skill("dir=$SKILL_DIR")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "/fake/skills/review" in sys_content

    def test_out_of_range_positional(self, persona: Persona) -> None:
        """AC-4-5: $3 with only 2 args → empty string"""
        skill = _make_skill("$3")
        result = run(skill, persona, "a b", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "$3" not in sys_content  # substituted
        # $3 → "" so that part is empty
        assert "Test persona" in sys_content


class TestRunPromptComposition:
    def test_system_prompt_contains_persona_and_skill(self, persona: Persona) -> None:
        """AC-5-1: system prompt includes persona instructions and skill body"""
        skill = _make_skill("skill body")
        result = run(skill, persona, "", _make_chat_input())
        assert result.chat_input.messages[0]["role"] == "system"
        sys_content = result.chat_input.messages[0]["content"]
        assert "Test persona" in sys_content
        assert "skill body" in sys_content

    def test_skill_model_overrides(self, persona: Persona) -> None:
        """AC-5-2: when skill.meta.model is set, returned model uses skill value"""
        skill = _make_skill("body", model="claude-opus-4-6")
        result = run(skill, persona, "", _make_chat_input(model="default-model"))
        assert result.chat_input.model == "claude-opus-4-6"

    def test_null_model_inherits(self, persona: Persona) -> None:
        """AC-5-3: when skill.meta.model is null, inherit chat_input.model"""
        skill = _make_skill("body", model=None)
        result = run(skill, persona, "", _make_chat_input(model="default-model"))
        assert result.chat_input.model == "default-model"

    def test_user_message_preserved(self, persona: Persona) -> None:
        """Original user message is preserved"""
        skill = _make_skill("body")
        chat_input = _make_chat_input()
        result = run(skill, persona, "", chat_input)
        user_msgs = [m for m in result.chat_input.messages if m["role"] == "user"]
        assert len(user_msgs) == 1
        assert user_msgs[0]["content"] == "hello"


class TestSkillRunResult:
    def test_returns_skill_run_result_instance(self, persona: Persona) -> None:
        result = run(_make_skill("body"), persona, "", _make_chat_input())
        assert isinstance(result, SkillRunResult)

    def test_diagnostics_defaults_to_empty_list(self, persona: Persona) -> None:
        result = run(_make_skill("body"), persona, "", _make_chat_input())
        assert result.diagnostics == []

    def test_expected_markers_from_produces(self, persona: Persona) -> None:
        produces = ProducesSpec(status_markers=["DONE", "ERROR"])
        skill = _make_skill("body", produces=produces, skill_io="v1")
        result = run(skill, persona, "", _make_chat_input())
        assert result.expected_markers == ["DONE", "ERROR"]
        assert result.skill_io == "v1"

    def test_expected_markers_empty_when_no_produces(self, persona: Persona) -> None:
        skill = _make_skill("body", produces=None, skill_io="legacy")
        result = run(skill, persona, "", _make_chat_input())
        assert result.expected_markers == []
        assert result.skill_io == "legacy"


@pytest.fixture
def restore_skill_config():
    from mltgnt.config import get_skill_config, set_skill_config

    saved = get_skill_config()
    yield
    set_skill_config(saved)


class TestRunEnvVarSubstitution:
    def test_repo_root_substitution(self, persona: Persona, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("REPO_ROOT", "/path/to/host")
        skill = _make_skill("root=$REPO_ROOT")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "/path/to/host" in sys_content

    def test_repo_root_empty_when_unset(self, persona: Persona, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("REPO_ROOT", raising=False)
        skill = _make_skill("root=[$REPO_ROOT]")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "root=[]" in sys_content


@pytest.mark.usefixtures("restore_skill_config")
class TestRunPassthroughEnv:
    def test_declared_key_is_substituted(self, persona: Persona, monkeypatch: pytest.MonkeyPatch) -> None:
        from mltgnt.config import SkillConfig, set_skill_config

        set_skill_config(SkillConfig(passthrough_env=("DATA_ROOT",)))
        monkeypatch.setenv("DATA_ROOT", "/n")
        monkeypatch.setenv("NIKKI_ROOT", "/k")
        skill = _make_skill("a=$DATA_ROOT b=$NIKKI_ROOT")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "a=/n b=$NIKKI_ROOT" in sys_content

    def test_default_substitutes_nothing(self, persona: Persona, monkeypatch: pytest.MonkeyPatch) -> None:
        from mltgnt.config import SkillConfig, set_skill_config

        set_skill_config(SkillConfig())
        monkeypatch.setenv("DATA_ROOT", "/n")
        monkeypatch.setenv("NIKKI_ROOT", "/k")
        skill = _make_skill("a=$DATA_ROOT b=$NIKKI_ROOT")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "a=$DATA_ROOT b=$NIKKI_ROOT" in sys_content

    def test_declared_key_empty_when_unset(self, persona: Persona, monkeypatch: pytest.MonkeyPatch) -> None:
        from mltgnt.config import SkillConfig, set_skill_config

        set_skill_config(SkillConfig(passthrough_env=("DATA_ROOT",)))
        monkeypatch.delenv("DATA_ROOT", raising=False)
        skill = _make_skill("root=[$DATA_ROOT]")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "root=[]" in sys_content

    def test_builtin_takes_precedence(self, persona: Persona, monkeypatch: pytest.MonkeyPatch) -> None:
        from mltgnt.config import SkillConfig, set_skill_config

        set_skill_config(SkillConfig(passthrough_env=("ARGUMENTS",)))
        monkeypatch.setenv("ARGUMENTS", "from-env")
        skill = _make_skill("args=$ARGUMENTS")
        result = run(skill, persona, "from-arg", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "args=from-arg" in sys_content
        assert "from-env" not in sys_content


class TestRunExtraContext:
    """Issue #3021: context injection via extra_context."""

    def test_extra_context_appends_section(self, persona: Persona) -> None:
        """When extra_context is passed, the production context header is inserted into the system prompt."""
        skill = _make_skill("skill body")
        result = run(
            skill,
            persona,
            "",
            _make_chat_input(),
            extra_context="knowledge and memory snippet",
        )
        sys_content = result.chat_input.messages[0]["content"]
        assert "skill body" in sys_content
        assert "## Context" in sys_content
        assert "knowledge and memory snippet" in sys_content
        # Context is appended after the skill body
        assert sys_content.index("skill body") < sys_content.index("## Context")

    def test_extra_context_none_is_backward_compatible(self, persona: Persona) -> None:
        """Without extra_context / None, output matches prior behavior."""
        skill = _make_skill("skill body")
        chat_input = _make_chat_input()
        without = run(skill, persona, "", chat_input)
        with_none = run(skill, persona, "", chat_input, extra_context=None)
        assert without.chat_input.messages[0]["content"] == with_none.chat_input.messages[0]["content"]
        assert "## Context" not in without.chat_input.messages[0]["content"]


class TestRunProduces:
    def test_run_sets_produces(self, persona: Persona) -> None:
        """AC-3: run() return value includes produces"""
        produces = ProducesSpec(content_type="text/plain", status_markers=["DONE"])
        skill = _make_skill("body", skill_io="v1", produces=produces)
        result = run(skill, persona, "", _make_chat_input())
        assert result.produces is produces
        assert result.skill_io == "v1"
