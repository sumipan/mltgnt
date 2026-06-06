"""
tests/test_skill/test_slash_command_dispatch.py — #208 切り分けテスト。

/persona-create がスキル実行パスに乗らない問題を再現・切り分けする。
仮説:
  ① resolve_skill() がそもそもマッチしない（名前食い違い）
  ② マッチはするが実行パスに乗らない（ルーティング側の問題）
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mltgnt.routing.agentic_discover import DiscoverResult
from mltgnt.skill.loader import discover, load
from mltgnt.skill.matcher import match
from mltgnt.skill.models import SkillMatchResult, SkillMeta
from mltgnt.skill import resolve_skill


def _mock_agentic_unresolved():
    patcher = patch("mltgnt.skill.matcher.AgenticSkillDiscoverer")
    mock_cls = patcher.start()
    mock_discoverer = MagicMock()
    mock_discoverer.discover.return_value = DiscoverResult(kind="unresolved")
    mock_cls.return_value = mock_discoverer
    return patcher


# --------------- matcher 単体テスト（仮説①） ---------------

def _meta(name: str) -> SkillMeta:
    return SkillMeta(
        name=name,
        description=f"{name} description",
        argument_hint="",
        model=None,
        path=Path(f"/fake/skills/{name}/SKILL.md"),
    )


SKILLS_WITH_HYPHEN = {
    "review": _meta("review"),
    "persona-create": _meta("persona-create"),
    "diary-review-persona_s": _meta("diary-review-persona_s"),
}


class TestHyphenatedSlashCommand:
    """ハイフン入りスキル名の match() テスト。"""

    async def test_persona_create_matches(self) -> None:
        """① /persona-create がそもそもマッチするか"""
        result = await match("/persona-create persona_k", SKILLS_WITH_HYPHEN, persona_skills=None)
        assert result.decisive is not None
        assert result.decisive.name == "persona-create"
        assert result.arguments == "persona_k"

    async def test_persona_create_no_args(self) -> None:
        """/persona-create 引数なしでもマッチ"""
        result = await match("/persona-create", SKILLS_WITH_HYPHEN, persona_skills=None)
        assert result.decisive is not None
        assert result.decisive.name == "persona-create"
        assert result.arguments == ""

    async def test_triple_hyphen_name(self) -> None:
        """3段ハイフン名でもマッチ"""
        result = await match("/diary-review-persona_s", SKILLS_WITH_HYPHEN, persona_skills=None)
        assert result.decisive is not None
        assert result.decisive.name == "diary-review-persona_s"

    async def test_persona_create_filtered_by_persona_skills(self) -> None:
        """persona_skills に含まれない場合は decisive=None"""
        result = await match(
            "/persona-create persona_k",
            SKILLS_WITH_HYPHEN,
            persona_skills=["review"],
        )
        assert result.decisive is None

    async def test_persona_create_allowed_by_persona_skills(self) -> None:
        """persona_skills に含まれればマッチ"""
        result = await match(
            "/persona-create persona_k",
            SKILLS_WITH_HYPHEN,
            persona_skills=["persona-create"],
        )
        assert result.decisive is not None
        assert result.decisive.name == "persona-create"


# --------------- Slack 経由入力の前処理テスト ---------------

class TestSlackInputEdgeCases:
    """Slack メッセージ特有の入力パターンでマッチが落ちないか。
    LLM フォールバックをモックし、スラッシュパターン単体の挙動を検証する。
    """

    async def test_leading_whitespace(self) -> None:
        """先頭にスペースがあるとスラッシュパターンにマッチしないが、literal matcher が拾う"""
        agentic_patcher = _mock_agentic_unresolved()
        try:
            with patch("mltgnt.skill.matcher._match_by_llm", new=AsyncMock(return_value=None)):
                result = await match(" /persona-create persona_k", SKILLS_WITH_HYPHEN, persona_skills=None)
            assert result.decisive is not None
            assert result.decisive.name == "persona-create"
            assert result.rationale.startswith("literal:")
        finally:
            agentic_patcher.stop()

    async def test_leading_newline(self) -> None:
        """先頭に改行があるとスラッシュパターンにマッチしないが、literal matcher が拾う"""
        agentic_patcher = _mock_agentic_unresolved()
        try:
            with patch("mltgnt.skill.matcher._match_by_llm", new=AsyncMock(return_value=None)):
                result = await match("\n/persona-create persona_k", SKILLS_WITH_HYPHEN, persona_skills=None)
            assert result.decisive is not None
            assert result.decisive.name == "persona-create"
            assert result.rationale.startswith("literal:")
        finally:
            agentic_patcher.stop()

    async def test_multiline_with_slash_on_first_line(self) -> None:
        """/name が先頭行にあり、後続に改行テキストがある場合"""
        result = await match("/persona-create persona_k\nよろしくお願いします", SKILLS_WITH_HYPHEN, persona_skills=None)
        assert result.decisive is not None
        assert result.decisive.name == "persona-create"
        assert "persona_k" in result.arguments
        assert "よろしくお願いします" in result.arguments

    async def test_slash_in_middle_of_text(self) -> None:
        """テキスト中に /name があるとスラッシュパターンには非マッチだが、literal matcher が拾う"""
        agentic_patcher = _mock_agentic_unresolved()
        try:
            with patch("mltgnt.skill.matcher._match_by_llm", new=AsyncMock(return_value=None)):
                result = await match("今日 /persona-create を使いたい", SKILLS_WITH_HYPHEN, persona_skills=None)
            assert result.decisive is not None
            assert result.decisive.name == "persona-create"
            assert result.rationale.startswith("literal:")
        finally:
            agentic_patcher.stop()


# --------------- discover + match 統合テスト（仮説① ファイルシステム） ---------------

PERSONA_CREATE_SKILL_MD = """\
---
name: persona-create
description: >
  人物のペルソナファイルを自動生成する。
argument_hint: "<人物名>"
model: null
---

本文ここ
"""


def _write_skill(tmp_path: Path, rel: str, content: str) -> Path:
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


class TestDiscoverAndMatchIntegration:
    """discover() で見つけた skills dict を match() に渡す統合テスト。"""

    def test_discover_finds_hyphenated_skill(self, tmp_path: Path) -> None:
        """persona-create ディレクトリの SKILL.md が discover される"""
        _write_skill(tmp_path, "persona-create/SKILL.md", PERSONA_CREATE_SKILL_MD)
        skills = discover([tmp_path])
        assert "persona-create" in skills

    async def test_discover_then_match(self, tmp_path: Path) -> None:
        """discover → match のパイプラインで /persona-create がマッチ"""
        _write_skill(tmp_path, "persona-create/SKILL.md", PERSONA_CREATE_SKILL_MD)
        skills = discover([tmp_path])
        result = await match("/persona-create persona_k", skills, persona_skills=None)
        assert result.decisive is not None
        assert result.decisive.name == "persona-create"
        assert result.arguments == "persona_k"

    async def test_discover_then_match_then_load(self, tmp_path: Path) -> None:
        """discover → match → load フルパイプライン"""
        _write_skill(tmp_path, "persona-create/SKILL.md", PERSONA_CREATE_SKILL_MD)
        skills = discover([tmp_path])
        result = await match("/persona-create persona_k", skills, persona_skills=None)
        assert result.decisive is not None
        skill_file = load(result.decisive)
        assert skill_file.meta.name == "persona-create"
        assert "本文ここ" in skill_file.body


# --------------- resolve_skill 統合テスト（仮説② ルーティング側） ---------------

class TestResolveSkillIntegration:
    """resolve_skill() の結合テスト。ファイルシステムから実際に解決する。"""

    async def test_resolve_persona_create(self, tmp_path: Path) -> None:
        """resolve_skill が /persona-create を解決できる"""
        _write_skill(tmp_path, "persona-create/SKILL.md", PERSONA_CREATE_SKILL_MD)
        result = await resolve_skill("/persona-create persona_k", [tmp_path])
        assert result is not None
        skill_file, args = result
        assert skill_file.meta.name == "persona-create"
        assert args == "persona_k"

    async def test_resolve_persona_create_with_persona_filter_pass(self, tmp_path: Path) -> None:
        """persona_skills に含まれていれば解決"""
        _write_skill(tmp_path, "persona-create/SKILL.md", PERSONA_CREATE_SKILL_MD)
        result = await resolve_skill(
            "/persona-create persona_k",
            [tmp_path],
            persona_skills=["persona-create"],
        )
        assert result is not None

    async def test_resolve_persona_create_with_persona_filter_block(self, tmp_path: Path) -> None:
        """persona_skills に含まれてなければ None"""
        _write_skill(tmp_path, "persona-create/SKILL.md", PERSONA_CREATE_SKILL_MD)
        result = await resolve_skill(
            "/persona-create persona_k",
            [tmp_path],
            persona_skills=["review"],
        )
        assert result is None

    async def test_resolve_plain_text_returns_none(self, tmp_path: Path) -> None:
        """スラッシュなし平文は LLM をモックした場合 None（スラッシュ/triggers マッチなし）"""
        _write_skill(tmp_path, "persona-create/SKILL.md", PERSONA_CREATE_SKILL_MD)
        agentic_patcher = _mock_agentic_unresolved()
        try:
            with patch("mltgnt.skill.matcher._match_by_llm", new=AsyncMock(return_value=None)):
                result = await resolve_skill("ペルソナ作って", [tmp_path])
            assert result is None
        finally:
            agentic_patcher.stop()

    async def test_resolve_with_empty_paths(self) -> None:
        """空パスリスト → None"""
        result = await resolve_skill("/persona-create foo", [])
        assert result is None

    async def test_resolve_skill_passes_matcher_model(self, tmp_path: Path) -> None:
        """matcher_model="custom" が match() に model="custom" として渡される"""
        _write_skill(tmp_path, "persona-create/SKILL.md", PERSONA_CREATE_SKILL_MD)
        no_match = SkillMatchResult(decisive=None, candidates=[], rationale="none", arguments="hello")
        with patch("mltgnt.skill.match", new=AsyncMock(return_value=no_match)) as mock_match:
            await resolve_skill("hello", [tmp_path], matcher_model="custom-model")
            mock_match.assert_called_once()
            _, kwargs = mock_match.call_args
            assert kwargs.get("model") == "custom-model"

    async def test_resolve_with_real_skills_dir(self) -> None:
        """実際の skills/ ディレクトリから解決（SKILL.md が存在する場合のみ）"""
        real_skills_dir = Path("/Users/ngystks/Github/diary/skills")
        skill_md = real_skills_dir / "persona-create" / "SKILL.md"
        if not skill_md.exists():
            pytest.skip("skills/persona-create/SKILL.md が存在しない")
        result = await resolve_skill("/persona-create テスト人物", [real_skills_dir])
        assert result is not None, (
            "実際の skills/persona-create/SKILL.md が存在するのに "
            "resolve_skill が None を返した — discover or match に問題あり"
        )
        skill_file, args = result
        assert skill_file.meta.name == "persona-create"
        assert args == "テスト人物"
