"""
tests/test_skill/test_matcher.py — unit tests for matcher.match.

Design: Issue #124 §8 AC-3, Issue #1384 U5
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mltgnt.routing.agentic_discover import DiscoverResult
from mltgnt.skill.matcher import match, match_pipeline, match_triggers_only, split_pipe_segments
from mltgnt.skill.models import SkillMeta


def _mock_agentic_unresolved():
    """Patch that forces AgenticSkillDiscoverer to unresolved."""
    patcher = patch("mltgnt.skill.matcher.AgenticSkillDiscoverer")
    mock_cls = patcher.start()
    mock_discoverer = MagicMock()
    mock_discoverer.discover.return_value = DiscoverResult(kind="unresolved")
    mock_cls.return_value = mock_discoverer
    return patcher, mock_cls, mock_discoverer



def _capture_llm_call(return_value=None):
    if return_value is None:
        return_value = MagicMock(ok=True, stdout="none")
    captured: list[dict] = []

    def _fake(*args, **kwargs):
        captured.append(kwargs)
        return return_value

    return captured, _fake


def _meta(name: str, triggers: list[str] | None = None) -> SkillMeta:
    return SkillMeta(
        name=name,
        description=f"{name} description",
        argument_hint="",
        model=None,
        path=Path(f"/fake/skills/{name}/SKILL.md"),
        triggers=triggers or [],
    )


SKILLS = {
    "review": _meta("review"),
    "edit": _meta("edit"),
}


class TestMatch:
    @pytest.mark.asyncio
    async def test_match_with_persona_filter(self) -> None:
        """AC-3-1: /review + review in persona_skills → match"""
        result = await match("/review notes/2026-04-17.md", SKILLS, persona_skills=["review", "edit"])
        assert result.decisive is not None
        assert result.decisive.name == "review"
        assert result.arguments == "notes/2026-04-17.md"
        assert result.rationale == "slash:review"

    @pytest.mark.asyncio
    async def test_match_filtered_out_by_persona(self) -> None:
        """AC-3-2: /review but review not in persona_skills → decisive=None"""
        result = await match("/review notes/2026-04-17.md", SKILLS, persona_skills=["edit"])
        assert result.decisive is None
        assert result.rationale == "none"

    @pytest.mark.asyncio
    async def test_unknown_skill(self) -> None:
        """AC-3-3: /unknown → decisive=None"""
        result = await match("/unknown args", SKILLS, persona_skills=None)
        assert result.decisive is None
        assert result.rationale == "none"

    @pytest.mark.asyncio
    async def test_plain_message(self) -> None:
        """AC-3-4: plain message → triggers/LLM fallback (LLM mocked)"""
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("none"),
            ):
                result = await match("plain message", SKILLS, persona_skills=None)
                assert result.decisive is None
                assert result.rationale == "none"
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    async def test_no_arguments(self) -> None:
        """AC-3-5: /review with no args → arguments = "" """
        result = await match("/review", SKILLS, persona_skills=["review"])
        assert result.decisive is not None
        assert result.decisive.name == "review"
        assert result.arguments == ""
        assert result.rationale == "slash:review"

    @pytest.mark.asyncio
    async def test_multiple_spaces(self) -> None:
        """AC-3-6: /review  a  b  c (multiple spaces) → arguments = "a  b  c" """
        result = await match("/review  a  b  c", SKILLS, persona_skills=None)
        assert result.decisive is not None
        assert result.decisive.name == "review"
        assert result.arguments == "a  b  c"

    @pytest.mark.asyncio
    async def test_no_persona_filter(self) -> None:
        """persona_skills=None means no filter"""
        result = await match("/review args", SKILLS, persona_skills=None)
        assert result.decisive is not None

    @pytest.mark.asyncio
    async def test_literal_match(self) -> None:
        """AC1: literal name match → rationale=literal:<name>"""
        result = await match("please do a review", SKILLS, persona_skills=None)
        assert result.decisive is not None
        assert result.decisive.name == "review"
        assert result.arguments == "please do a review"
        assert result.rationale == "literal:review"

    @pytest.mark.asyncio
    async def test_literal_multiple_hits_falls_through(self) -> None:
        """AC1: multiple literal hits → fall back to triggers/LLM"""
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("none"),
            ):
                result = await match("both review and edit", SKILLS, persona_skills=None)
                assert result.decisive is None
        finally:
            agentic_patcher.stop()


class TestMatcherModel:
    @pytest.mark.asyncio
    async def test_model_passed_to_llm(self) -> None:
        """model arg is passed through to the llm_call LLM call"""
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            captured, fake = _capture_llm_call()
            with patch("mltgnt.skill.matcher.llm_call", side_effect=fake):
                await match("hello", SKILLS, model="custom-model", engine="claude")
            assert captured[-1]["model"] == "custom-model"
        finally:
            agentic_patcher.stop()


def _fake_result(body: str = "none", ok: bool = True) -> MagicMock:
    return MagicMock(ok=ok, body=body, stderr="")


class TestMatcherEngine:
    """Issue #3806: engine is selectable for the LLM and discover stages."""

    DISCOVER_SKILLS = {
        "greet": SkillMeta(
            name="greet",
            description="hello greeting",
            argument_hint="",
            model=None,
            path=Path("/fake/skills/greet/SKILL.md"),
            triggers=[],
        ),
    }

    async def _llm_stage_kwargs(self, **match_kwargs) -> dict:
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            captured, fake = _capture_llm_call(_fake_result("none"))
            with patch("mltgnt.skill.matcher.llm_call", side_effect=fake):
                await match("hello", SKILLS, **match_kwargs)
            return captured[-1]
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("engine", "expected_model"),
        [
            ("cursor", None),
            ("codex", None),
        ],
    )
    async def test_llm_stage_engine(self, engine: str, expected_model: str | None) -> None:
        kwargs = await self._llm_stage_kwargs(engine=engine)
        assert kwargs["engine"] == engine
        assert kwargs["model"] == expected_model
        assert kwargs["timeout"] == 30

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("engine", "expected_model"),
        [
            ("cursor", None),
            ("codex", None),
        ],
    )
    async def test_discover_stage_engine(
        self, engine: str, expected_model: str | None
    ) -> None:
        captured, fake = _capture_llm_call(_fake_result("UNRESOLVED"))
        with patch("mltgnt.skill.matcher.llm_call", side_effect=fake):
            result = await match("hello", self.DISCOVER_SKILLS, engine=engine)
        assert result.decisive is None
        assert len(captured) == 2
        for kw in captured:
            assert kw["engine"] == engine
            assert kw["model"] == expected_model
            assert kw["timeout"] == 30

    @pytest.mark.asyncio
    async def test_explicit_model_kept_for_non_claude(self) -> None:
        kwargs = await self._llm_stage_kwargs(engine="cursor", model="custom-model")
        assert kwargs["engine"] == "cursor"
        assert kwargs["model"] == "custom-model"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("engine", [None, ""])
    async def test_no_engine_skips_llm_stages(self, engine: str | None) -> None:
        """Issue #8358: no engine skips AgenticSkillDiscoverer and llm_call."""
        with (
            patch("mltgnt.skill.matcher.llm_call") as mock_llm,
            patch("mltgnt.skill.matcher.AgenticSkillDiscoverer") as mock_cls,
        ):
            result = await match("plain greeting", SKILLS, engine=engine)
        assert result.decisive is None
        assert result.rationale == "none"
        mock_llm.assert_not_called()
        mock_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_claude_engine_defers_model_to_engine(self) -> None:
        """Issue #8358: engine=claude with model=None does not inject a matcher model."""
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            captured, fake = _capture_llm_call(_fake_result("none"))
            with patch("mltgnt.skill.matcher.llm_call", side_effect=fake):
                await match("hello", SKILLS, engine="claude", model=None)
            assert captured[-1] == {
                "engine": "claude",
                "model": None,
                "timeout": 30,
            }
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("engine", ["cursor", "codex"])
    @pytest.mark.parametrize("model", [None, ""])
    async def test_non_claude_does_not_use_default_model(
        self, engine: str, model: str | None
    ) -> None:
        # None lets ghdag resolve the engine default; "" fails its allowlist check.
        kwargs = await self._llm_stage_kwargs(engine=engine, model=model)
        assert kwargs["model"] is None

    @pytest.mark.asyncio
    async def test_unknown_engine_failure_is_soft(self) -> None:
        captured, fake = _capture_llm_call(_fake_result("", ok=False))
        with patch("mltgnt.skill.matcher.llm_call", side_effect=fake):
            result = await match("hello", self.DISCOVER_SKILLS, engine="unknown-engine")
        assert result.decisive is None
        assert result.rationale == "none"
        assert captured[-1]["engine"] == "unknown-engine"

    @pytest.mark.asyncio
    async def test_unknown_engine_exception_is_soft(self) -> None:
        with patch("mltgnt.skill.matcher.llm_call", side_effect=RuntimeError("boom")):
            result = await match("hello", self.DISCOVER_SKILLS, engine="unknown-engine")
        assert result.decisive is None
        assert result.rationale == "none"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("engine", [None, "claude", "cursor", "codex"])
    @pytest.mark.parametrize(
        "user_input",
        ["/review x", "please do a review", "run trig-edit now"],
    )
    async def test_deterministic_stages_skip_llm(
        self, engine: str | None, user_input: str
    ) -> None:
        skills = {"review": _meta("review"), "edit2": _meta("edit2", triggers=["trig-edit"])}
        kwargs = {} if engine is None else {"engine": engine}
        with patch("mltgnt.skill.matcher.llm_call") as mock:
            result = await match(user_input, skills, **kwargs)
        assert result.decisive is not None
        mock.assert_not_called()

    @pytest.mark.asyncio
    async def test_match_pipeline_passes_engine(self) -> None:
        no_match = MagicMock()
        engines: list[str | None] = []

        async def _record_match(*_a, **kwargs):
            engines.append(kwargs.get("engine"))
            return no_match

        with patch("mltgnt.skill.matcher.match", new=_record_match):
            results = await match_pipeline("/a x | plain text", SKILLS, engine="codex")
        assert results == [no_match, no_match]
        assert engines == ["codex", "codex"]


class TestMatchTriggersOnly:
    def test_match_by_trigger_keyword(self) -> None:
        """AC1: matches on trigger keywords"""
        skills = {"calendar": _meta("calendar", triggers=["schedule", "calendar"])}
        assert match_triggers_only("tell me the schedule", skills) == "calendar"

    def test_no_match(self) -> None:
        """AC1: non-matching input returns None"""
        skills = {"calendar": _meta("calendar", triggers=["schedule", "calendar"])}
        assert match_triggers_only("hello", skills) is None

    def test_empty_skills(self) -> None:
        """AC1: empty skills dict returns None"""
        assert match_triggers_only("schedule", {}) is None

    def test_empty_triggers_only(self) -> None:
        """AC1: skills with empty triggers only → None"""
        skills = {"calendar": _meta("calendar", triggers=[])}
        assert match_triggers_only("schedule", skills) is None

    def test_first_match_wins(self) -> None:
        """AC1: on multiple matches, return the first"""
        skills = {
            "calendar": _meta("calendar", triggers=["schedule"]),
            "schedule": _meta("schedule", triggers=["schedule"]),
        }
        assert match_triggers_only("tell me the schedule", skills) == "calendar"

    def test_no_persona_filter_parameter(self) -> None:
        """AC2: match against all entries (no persona filter)"""
        import inspect

        sig = inspect.signature(match_triggers_only)
        assert "persona_skills" not in sig.parameters

        skills = {
            "calendar": _meta("calendar", triggers=["schedule"]),
            "other": _meta("other", triggers=["other"]),
        }
        assert match_triggers_only("schedule", skills) == "calendar"


class TestAgenticDiscover:
    CALENDAR_SKILLS = {
        "calendar": _meta("calendar", triggers=[]),
        "journal": _meta("journal", triggers=[]),
    }

    @pytest.mark.asyncio
    async def test_agentic_selected(self) -> None:
        calendar_meta = self.CALENDAR_SKILLS["calendar"]
        with patch("mltgnt.skill.matcher.AgenticSkillDiscoverer") as mock_cls:
            mock_discoverer = MagicMock()
            mock_discoverer.discover.return_value = DiscoverResult(
                kind="selected", skill=calendar_meta
            )
            mock_cls.return_value = mock_discoverer
            result = await match(
                "tell me the schedule",
                self.CALENDAR_SKILLS,
                persona_skills=None,
                engine="claude",
            )
            assert result.decisive == calendar_meta
            assert result.rationale == "agentic:calendar"

    @pytest.mark.asyncio
    async def test_agentic_ambiguous(self) -> None:
        cal = self.CALENDAR_SKILLS["calendar"]
        journal = self.CALENDAR_SKILLS["journal"]
        with patch("mltgnt.skill.matcher.AgenticSkillDiscoverer") as mock_cls:
            mock_discoverer = MagicMock()
            mock_discoverer.discover.return_value = DiscoverResult(
                kind="ambiguous",
                candidates=[(cal, 0.8), (journal, 0.6)],
            )
            mock_cls.return_value = mock_discoverer
            result = await match(
                "tell me the schedule",
                self.CALENDAR_SKILLS,
                persona_skills=None,
                engine="claude",
            )
            assert result.decisive == cal
            assert result.rationale == "agentic-ambiguous:calendar"

    @pytest.mark.asyncio
    async def test_agentic_unresolved_falls_to_llm(self) -> None:
        review_meta = SKILLS["review"]
        with patch("mltgnt.skill.matcher.AgenticSkillDiscoverer") as mock_cls, patch(
            "mltgnt.skill.matcher.llm_call",
            side_effect=lambda *a, **k: _fake_result("review"),
        ):
            mock_discoverer = MagicMock()
            mock_discoverer.discover.return_value = DiscoverResult(kind="unresolved")
            mock_cls.return_value = mock_discoverer
            result = await match(
                "look this over for me", SKILLS, persona_skills=None, engine="claude"
            )
            assert result.decisive == review_meta
            assert result.rationale == "llm:review"

    @pytest.mark.asyncio
    async def test_agentic_exception_falls_to_llm(self) -> None:
        with patch("mltgnt.skill.matcher.AgenticSkillDiscoverer") as mock_cls, patch(
            "mltgnt.skill.matcher.llm_call",
            side_effect=lambda *a, **k: _fake_result("none"),
        ):
            mock_discoverer = MagicMock()
            mock_discoverer.discover.side_effect = RuntimeError("LLM down")
            mock_cls.return_value = mock_discoverer
            result = await match("hello", SKILLS, persona_skills=None, engine="claude")
            assert result.rationale == "none"


class TestSplitPipeSegments:
    def test_two_segments(self) -> None:
        assert split_pipe_segments("/skill-a foo | /skill-b") == ["/skill-a foo", "/skill-b"]

    def test_three_segments(self) -> None:
        assert split_pipe_segments("/skill-a foo | /skill-b bar | /skill-c") == [
            "/skill-a foo",
            "/skill-b bar",
            "/skill-c",
        ]

    def test_no_spaces_around_pipe(self) -> None:
        assert split_pipe_segments("/skill-a foo|bar") == ["/skill-a foo|bar"]

    def test_no_pipe(self) -> None:
        assert split_pipe_segments("plain text") == ["plain text"]


class TestMatchPipeline:
    PIPELINE_SKILLS = {
        "skill-a": _meta("skill-a"),
        "skill-b": _meta("skill-b"),
        "skill-c": _meta("skill-c"),
    }

    @pytest.mark.asyncio
    async def test_two_skill_pipeline(self) -> None:
        results = await match_pipeline("/skill-a foo | /skill-b", self.PIPELINE_SKILLS)
        assert len(results) == 2
        assert results[0].decisive is not None
        assert results[0].decisive.name == "skill-a"
        assert results[0].arguments == "foo"
        assert results[1].decisive is not None
        assert results[1].decisive.name == "skill-b"
        assert results[1].arguments == ""

    @pytest.mark.asyncio
    async def test_single_skill_backward_compat(self) -> None:
        results = await match_pipeline("/single-skill arg", {"single-skill": _meta("single-skill")})
        assert len(results) == 1
        assert results[0].decisive is not None
        assert results[0].decisive.name == "single-skill"
        assert results[0].arguments == "arg"

    @pytest.mark.asyncio
    async def test_trigger_pipeline(self) -> None:
        skills = {
            "skill-a": _meta("skill-a", triggers=["trigger-a"]),
            "skill-b": _meta("skill-b", triggers=["trigger-b"]),
        }
        results = await match_pipeline("trigger-a | trigger-b", skills)
        assert len(results) == 2
        assert results[0].decisive is not None
        assert results[0].decisive.name == "skill-a"
        assert results[1].decisive is not None
        assert results[1].decisive.name == "skill-b"


HYBRID_SKILLS = {
    "persona": _meta("persona"),
    "review": _meta("review"),
}

HYBRID_TRIGGER_SKILLS = {
    "persona": _meta("persona", triggers=["make a character profile"]),
    "review": _meta("review", triggers=["critique this"]),
}


class TestHybridSkillMatching:
    @pytest.mark.asyncio
    async def test_slash_persona_allowed_for_persona_filter(self):
        result = await match("/persona tanaka", HYBRID_SKILLS, persona_skills=["persona"])
        assert result.decisive and result.decisive.name == "persona"
        assert result.arguments == "tanaka"
        assert result.rationale == "slash:persona"

    @pytest.mark.asyncio
    async def test_slash_persona_blocked_by_persona_filter(self):
        result = await match("/persona tanaka", HYBRID_SKILLS, persona_skills=["review"])
        assert result.decisive is None

    @pytest.mark.asyncio
    async def test_slash_unknown_skill_returns_no_match(self):
        result = await match("/unknown arg", HYBRID_SKILLS, persona_skills=None)
        assert result.decisive is None

    @pytest.mark.asyncio
    async def test_plain_message_without_match_returns_none(self):
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("none"),
            ):
                result = await match("plain message", HYBRID_SKILLS, persona_skills=None)
                assert result.decisive is None
                assert result.rationale == "none"
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    async def test_trigger_substring_selects_skill(self):
        result = await match("please make a character profile", HYBRID_TRIGGER_SKILLS, persona_skills=None)
        assert result.decisive and result.decisive.name == "persona"
        assert result.rationale == "trigger:make a character profile"

    @pytest.mark.asyncio
    async def test_trigger_miss_yields_no_decisive_match(self):
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("none"),
            ):
                skills = {"persona": _meta("persona", triggers=["make a character profile"])}
                result = await match("what is the weather today?", skills, persona_skills=None)
                assert result.decisive is None
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    async def test_trigger_hit_blocked_by_persona_filter(self):
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("none"),
            ):
                skills = {"persona": _meta("persona", triggers=["make a character profile"])}
                result = await match("I want to make a character profile", skills, persona_skills=["review"])
                assert result.decisive is None
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    async def test_multiple_trigger_hits_pick_first_skill(self):
        skills = {
            "a_skill": _meta("a_skill", triggers=["match"]),
            "b_skill": _meta("b_skill", triggers=["match"]),
        }
        result = await match("a matching message", skills, persona_skills=None)
        assert result.decisive and result.decisive.name == "a_skill"

    @pytest.mark.asyncio
    async def test_llm_stage_can_select_registered_skill(self):
        skills = {"review": _meta("review", triggers=[])}
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("review"),
            ):
                result = await match(
                    "look this over for me",
                    skills,
                    persona_skills=None,
                    engine="claude",
                )
                assert result.decisive and result.decisive.name == "review"
                assert result.rationale == "llm:review"
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    async def test_llm_stage_none_keeps_no_match(self):
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("none"),
            ):
                result = await match(
                    "good morning", HYBRID_TRIGGER_SKILLS, persona_skills=None, engine="claude"
                )
                assert result.decisive is None
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    async def test_slash_beats_trigger_on_same_input(self):
        result = await match("/persona tanaka", HYBRID_TRIGGER_SKILLS, persona_skills=None)
        assert result.decisive and result.rationale.startswith("slash:")

    @pytest.mark.asyncio
    async def test_literal_beats_trigger_and_llm(self):
        result = await match("please do a review", HYBRID_SKILLS, persona_skills=None)
        assert result.decisive and result.rationale == "literal:review"

    @pytest.mark.asyncio
    async def test_trigger_beats_llm_when_substring_hits(self):
        result = await match("please make a character profile", HYBRID_TRIGGER_SKILLS, persona_skills=None)
        assert result.decisive and result.rationale.startswith("trigger:")

    def test_match_by_triggers_returns_full_message_as_args(self):
        from mltgnt.skill.matcher import _match_by_triggers

        skills = {"persona": _meta("persona", triggers=["make a character profile"])}
        result = _match_by_triggers("please make a character profile", skills, None)
        assert result is not None
        _, args = result
        assert args == "please make a character profile"

    def test_match_by_triggers_returns_none_when_no_hit(self):
        from mltgnt.skill.matcher import _match_by_triggers

        skills = {"persona": _meta("persona", triggers=["make a character profile"])}
        assert _match_by_triggers("what is the weather today?", skills, None) is None


class TestLlmReplyParsing:
    """Ref #9190 — tolerate wrapped LLM skill-classification replies."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "llm_body",
        [
            "```\nreview\n```",
            '"review"',
            "Answer below\nreview.",
        ],
    )
    async def test_llm_reply_with_wrapping_selects_skill(self, llm_body: str) -> None:
        skills = {"review": _meta("review", triggers=[])}
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result(llm_body),
            ):
                result = await match(
                    "look this over",
                    skills,
                    persona_skills=None,
                    engine="claude",
                )
            assert result.decisive is not None
            assert result.decisive.name == "review"
            assert result.rationale == "llm:review"
        finally:
            agentic_patcher.stop()

    @pytest.mark.asyncio
    async def test_llm_unreadable_reply_has_distinct_rationale(self) -> None:
        skills = {"review": _meta("review", triggers=[])}
        agentic_patcher, _, _ = _mock_agentic_unresolved()
        try:
            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("none"),
            ):
                none_result = await match(
                    "ambiguous request",
                    skills,
                    persona_skills=None,
                    engine="claude",
                )
            assert none_result.decisive is None
            assert none_result.rationale == "none"

            with patch(
                "mltgnt.skill.matcher.llm_call",
                side_effect=lambda *a, **k: _fake_result("I cannot decide"),
            ):
                unreadable = await match(
                    "ambiguous request",
                    skills,
                    persona_skills=None,
                    engine="claude",
                )
            assert unreadable.decisive is None
            assert unreadable.rationale == "llm:unreadable"
        finally:
            agentic_patcher.stop()

