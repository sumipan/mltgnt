"""
tests/test_skill/test_runner.py — runner.run のユニットテスト。

設計: Issue #124 §8 AC-4, AC-5, Issue #1384 U6
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mltgnt.interfaces.types import ChatInput
from mltgnt.skill.models import ProducesSpec, SkillFile, SkillMeta, SkillRunResult
from mltgnt.skill.runner import run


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


def _make_persona(name: str = "persona_t") -> MagicMock:
    persona = MagicMock()
    persona.name = name
    persona.format_prompt = lambda instruction: f"[PERSONA:{name}]\n{instruction}"
    return persona


def _make_chat_input(model: str | None = "default-model") -> ChatInput:
    return ChatInput(
        source="test",
        session_key="session-1",
        messages=[{"role": "user", "content": "hello"}],
        model=model,
    )


class TestRunVariableSubstitution:
    def test_arguments_and_positional(self) -> None:
        """AC-4-1: $ARGUMENTS, $0, $1 置換"""
        skill = _make_skill("file=$0 mode=$1 all=$ARGUMENTS")
        persona = _make_persona()
        result = run(skill, persona, "日記/2026-04-17.md critique", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "日記/2026-04-17.md critique" in sys_content  # $ARGUMENTS
        assert "file=日記/2026-04-17.md" in sys_content       # $0
        assert "mode=critique" in sys_content                  # $1

    def test_empty_arguments(self) -> None:
        """AC-4-2: 空引数 → $ARGUMENTS → "", $0 → ""」"""
        skill = _make_skill("args=[$ARGUMENTS] pos=[$0]")
        persona = _make_persona()
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "args=[]" in sys_content
        assert "pos=[]" in sys_content

    def test_persona_substitution(self) -> None:
        """AC-4-3: $PERSONA → ペルソナ名"""
        skill = _make_skill("persona=$PERSONA")
        persona = _make_persona("persona_t")
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "persona_t" in sys_content

    def test_skill_dir_substitution(self) -> None:
        """AC-4-4: $SKILL_DIR → SKILL.md の親ディレクトリ"""
        skill = _make_skill("dir=$SKILL_DIR")
        persona = _make_persona()
        result = run(skill, persona, "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "/fake/skills/review" in sys_content

    def test_out_of_range_positional(self) -> None:
        """AC-4-5: $3 だが引数が2つ → 空文字"""
        skill = _make_skill("$3")
        persona = _make_persona()
        result = run(skill, persona, "a b", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "$3" not in sys_content  # 置換されている
        # $3 → "" なのでその部分は空
        assert "[PERSONA:" in sys_content


class TestRunPromptComposition:
    def test_system_prompt_contains_persona_and_skill(self) -> None:
        """AC-5-1: システムプロンプトにペルソナ指示とスキル本文が含まれる"""
        skill = _make_skill("スキル本文")
        persona = _make_persona("persona_t")
        result = run(skill, persona, "", _make_chat_input())
        assert result.chat_input.messages[0]["role"] == "system"
        sys_content = result.chat_input.messages[0]["content"]
        assert "persona_t" in sys_content
        assert "スキル本文" in sys_content

    def test_skill_model_overrides(self) -> None:
        """AC-5-2: skill.meta.model が指定されれば返却 model がスキル側の値"""
        skill = _make_skill("body", model="claude-opus-4-6")
        result = run(skill, _make_persona(), "", _make_chat_input(model="default-model"))
        assert result.chat_input.model == "claude-opus-4-6"

    def test_null_model_inherits(self) -> None:
        """AC-5-3: skill.meta.model が null なら chat_input.model を引き継ぐ"""
        skill = _make_skill("body", model=None)
        result = run(skill, _make_persona(), "", _make_chat_input(model="default-model"))
        assert result.chat_input.model == "default-model"

    def test_user_message_preserved(self) -> None:
        """元のユーザーメッセージが引き継がれる"""
        skill = _make_skill("body")
        chat_input = _make_chat_input()
        result = run(skill, _make_persona(), "", chat_input)
        user_msgs = [m for m in result.chat_input.messages if m["role"] == "user"]
        assert len(user_msgs) == 1
        assert user_msgs[0]["content"] == "hello"

    def test_original_system_message_replaced(self) -> None:
        """元のシステムメッセージは新しいシステムプロンプトに差し替えられる"""
        skill = _make_skill("new system")
        chat_input = ChatInput(
            source="test",
            session_key="s",
            messages=[
                {"role": "system", "content": "old system"},
                {"role": "user", "content": "hi"},
            ],
            model=None,
        )
        result = run(skill, _make_persona(), "", chat_input)
        system_msgs = [m for m in result.chat_input.messages if m["role"] == "system"]
        assert len(system_msgs) == 1
        assert "old system" not in system_msgs[0]["content"]
        assert "new system" in system_msgs[0]["content"]


class TestSkillRunResult:
    def test_returns_skill_run_result_instance(self) -> None:
        result = run(_make_skill("body"), _make_persona(), "", _make_chat_input())
        assert isinstance(result, SkillRunResult)

    def test_diagnostics_defaults_to_empty_list(self) -> None:
        result = run(_make_skill("body"), _make_persona(), "", _make_chat_input())
        assert result.diagnostics == []

    def test_expected_markers_from_produces(self) -> None:
        produces = ProducesSpec(status_markers=["DONE", "ERROR"])
        skill = _make_skill("body", produces=produces, skill_io="v1")
        result = run(skill, _make_persona(), "", _make_chat_input())
        assert result.expected_markers == ["DONE", "ERROR"]
        assert result.skill_io == "v1"

    def test_expected_markers_empty_when_no_produces(self) -> None:
        skill = _make_skill("body", produces=None, skill_io="legacy")
        result = run(skill, _make_persona(), "", _make_chat_input())
        assert result.expected_markers == []
        assert result.skill_io == "legacy"


class TestRunEnvVarSubstitution:
    def test_nikki_root_substitution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NIKKI_ROOT", "/path/to/diary")
        skill = _make_skill("root=$NIKKI_ROOT")
        result = run(skill, _make_persona(), "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "/path/to/diary" in sys_content

    def test_repo_root_substitution(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("REPO_ROOT", "/path/to/nexus")
        skill = _make_skill("root=$REPO_ROOT")
        result = run(skill, _make_persona(), "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "/path/to/nexus" in sys_content

    def test_nikki_root_empty_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("NIKKI_ROOT", raising=False)
        skill = _make_skill("root=[$NIKKI_ROOT]")
        result = run(skill, _make_persona(), "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "root=[]" in sys_content

    def test_repo_root_empty_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("REPO_ROOT", raising=False)
        skill = _make_skill("root=[$REPO_ROOT]")
        result = run(skill, _make_persona(), "", _make_chat_input())
        sys_content = result.chat_input.messages[0]["content"]
        assert "root=[]" in sys_content


class TestRunExtraContext:
    """Issue #3021: extra_context によるコンテキスト注入。"""

    def test_extra_context_appends_section(self) -> None:
        """extra_context 渡し時にシステムプロンプトへ ## コンテキスト が挿入される。"""
        skill = _make_skill("スキル本文")
        result = run(
            skill,
            _make_persona(),
            "",
            _make_chat_input(),
            extra_context="知識と記憶の断片",
        )
        sys_content = result.chat_input.messages[0]["content"]
        assert "スキル本文" in sys_content
        assert "## コンテキスト" in sys_content
        assert "知識と記憶の断片" in sys_content
        # スキル本文の後にコンテキストが付く
        assert sys_content.index("スキル本文") < sys_content.index("## コンテキスト")

    def test_extra_context_none_is_backward_compatible(self) -> None:
        """extra_context 未渡し / None 時は従来と同一出力。"""
        skill = _make_skill("スキル本文")
        persona = _make_persona()
        chat_input = _make_chat_input()
        without = run(skill, persona, "", chat_input)
        with_none = run(skill, persona, "", chat_input, extra_context=None)
        assert without.chat_input.messages[0]["content"] == with_none.chat_input.messages[0]["content"]
        assert "## コンテキスト" not in without.chat_input.messages[0]["content"]


class TestWriteResultFrontmatter:
    def test_v1_writes_frontmatter(self, tmp_path: Path) -> None:
        """AC-3: skill_io=v1 スキルで result ファイルに frontmatter が書き込まれる"""
        from mltgnt.skill.runner import write_result_frontmatter

        result_path = tmp_path / "result.md"
        result_path.write_text("body content\n", encoding="utf-8")
        produces = ProducesSpec(
            content_type="text/markdown",
            status_markers=["ACCEPTED"],
        )
        run_result = SkillRunResult(
            chat_input=_make_chat_input(),
            expected_markers=["ACCEPTED"],
            skill_io="v1",
            produces=produces,
        )
        write_result_frontmatter(result_path, run_result)
        text = result_path.read_text(encoding="utf-8")
        assert text.startswith("---\n")
        assert "skill_io: v1" in text
        assert "content_type: text/markdown" in text
        assert "ACCEPTED" in text
        assert "body content" in text

    def test_legacy_noop(self, tmp_path: Path) -> None:
        """AC-3: skill_io=legacy スキルは noop"""
        from mltgnt.skill.runner import write_result_frontmatter

        result_path = tmp_path / "result.md"
        original = "legacy body\n"
        result_path.write_text(original, encoding="utf-8")
        run_result = SkillRunResult(
            chat_input=_make_chat_input(),
            expected_markers=[],
            skill_io="legacy",
            produces=ProducesSpec(content_type="text/markdown"),
        )
        write_result_frontmatter(result_path, run_result)
        assert result_path.read_text(encoding="utf-8") == original

    def test_produces_none_noop(self, tmp_path: Path) -> None:
        """AC-3: produces=None は noop"""
        from mltgnt.skill.runner import write_result_frontmatter

        result_path = tmp_path / "result.md"
        original = "no produces\n"
        result_path.write_text(original, encoding="utf-8")
        run_result = SkillRunResult(
            chat_input=_make_chat_input(),
            expected_markers=[],
            skill_io="v1",
            produces=None,
        )
        write_result_frontmatter(result_path, run_result)
        assert result_path.read_text(encoding="utf-8") == original

    def test_run_sets_produces(self) -> None:
        """AC-3: run() の戻り値に produces が載る"""
        produces = ProducesSpec(content_type="text/plain", status_markers=["DONE"])
        skill = _make_skill("body", skill_io="v1", produces=produces)
        result = run(skill, _make_persona(), "", _make_chat_input())
        assert result.produces is produces
        assert result.skill_io == "v1"
