"""Upstream output delivery for LLM skill actions (#9565)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.scheduler.actions.skill import run_skill
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.outcome import Outcome

from .skill_helpers import _ENQUEUE, _make_persona, _skill_job


def _make_skill_meta(name: str, tmp_path: Path, body: str) -> SkillMeta:
    skill_dir = tmp_path / "skills" / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        f"---\nname: {name}\ndescription: test skill\n---\n\n{body}",
        encoding="utf-8",
    )
    return SkillMeta(
        name=name,
        description="test skill",
        argument_hint="",
        model=None,
        path=skill_file,
        side_effects=None,
    )


def _capture_skill_prompt(
    tmp_path: Path,
    *,
    skill_body: str,
    upstream_output: str | None,
    enable_fanout: bool = False,
) -> str:
    persona_dir = _make_persona(tmp_path)
    meta = _make_skill_meta("test-skill", tmp_path, skill_body)
    action_args: dict = {"skill": "test-skill", "persona": "persona-a"}
    if enable_fanout:
        action_args["enable_fanout"] = True
    job = _skill_job(action_args=action_args)
    if upstream_output is not None:
        job.upstream_output = upstream_output
    captured: dict = {}

    def capture_enqueue(**kwargs):
        captured["prompt"] = kwargs["prompt"]
        return Outcome.ok("ok"), None

    (tmp_path / "jobs").mkdir(exist_ok=True)
    with patch(_ENQUEUE, side_effect=capture_enqueue):
        outcome = run_skill(
            job,
            persona_dir=persona_dir,
            skill_registry={"test-skill": meta},
            default_tz="Asia/Tokyo",
            repo_root=tmp_path,
        )
    assert outcome.outcome == "ok"
    return captured["prompt"]


class TestUpstreamOutputInSkillPrompt:
    @pytest.mark.parametrize(
        "skill_body",
        ["skill body", "see $ARGUMENTS_FILE"],
    )
    def test_upstream_output_is_appended_without_placeholder(
        self, tmp_path: Path, skill_body: str
    ) -> None:
        prompt = _capture_skill_prompt(
            tmp_path,
            skill_body=skill_body,
            upstream_output="PAY $0 LOAD",
        )
        assert prompt.endswith("\n\n## Upstream output\n\nPAY $0 LOAD")

    def test_upstream_output_is_embedded_once_with_placeholder(
        self, tmp_path: Path
    ) -> None:
        prompt = _capture_skill_prompt(
            tmp_path,
            skill_body="in: $ARGUMENTS.",
            upstream_output="PAYLOAD",
        )
        assert prompt.count("PAYLOAD") == 1
        assert "## Upstream output" not in prompt

    @pytest.mark.parametrize("upstream_output", [None, "  \n"])
    def test_blank_upstream_output_adds_no_section(
        self, tmp_path: Path, upstream_output: str | None
    ) -> None:
        prompt = _capture_skill_prompt(
            tmp_path,
            skill_body="skill body",
            upstream_output=upstream_output,
        )
        assert "## Upstream output" not in prompt

    def test_upstream_output_precedes_fanout_instructions(
        self, tmp_path: Path
    ) -> None:
        prompt = _capture_skill_prompt(
            tmp_path,
            skill_body="skill body",
            upstream_output="PAYLOAD",
            enable_fanout=True,
        )
        fanout_marker = prompt.index("```ghdag")
        payload_pos = prompt.index("PAYLOAD")
        assert payload_pos < fanout_marker
