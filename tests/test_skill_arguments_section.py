from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mltgnt.scheduler.actions.skill import _prepare_llm_skill_run, _SkillPersonaContext
from mltgnt.scheduler.fanout import fanout_prompt_suffix
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill import discover
from mltgnt.skill.runner import arguments_section, has_any_arguments_placeholder

SKILL_NAME = "argsec"


def _prompt(
    tmp_path: Path,
    body: str,
    action_args: dict[str, Any],
    upstream_output: str | None = None,
) -> str:
    skill_dir = tmp_path / "skills" / SKILL_NAME
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {SKILL_NAME}\ndescription: Arguments section test skill\n---\n{body}\n",
        encoding="utf-8",
    )
    meta = discover([tmp_path / "skills"])[SKILL_NAME]
    aa = {"skill": SKILL_NAME, **action_args}
    job = ScheduleJob(
        id="job-args",
        mode="scheduled",
        action="skill",
        notify="none",
        timezone="UTC",
        action_args=aa,
        upstream_output=upstream_output,
    )
    persona_ctx = _SkillPersonaContext(
        persona=None,
        engine="claude",
        model=None,
        context_persona_name="",
        chat_persona_name="",
    )
    prep, err = _prepare_llm_skill_run(
        job,
        meta=meta,
        skill_name=SKILL_NAME,
        aa=aa,
        persona_ctx=persona_ctx,
        repo_root=tmp_path,
        default_tz="UTC",
        declaration_context=None,
    )
    assert prep is not None, err
    return prep.prompt


def test_body_without_placeholder_gets_arguments_section(tmp_path: Path) -> None:
    prompt = _prompt(tmp_path, "Do the task.", {"argv": ["--mode", "deep"]})
    assert prompt.count("--mode deep") == 1
    assert prompt.endswith("\n\n## Arguments\n\n--mode deep")


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("Run with: $ARGUMENTS.", "Run with: --mode deep."),
        ("Mode is $1.", "Mode is deep."),
    ],
)
def test_body_with_placeholder_has_no_arguments_section(
    tmp_path: Path, body: str, expected: str
) -> None:
    prompt = _prompt(tmp_path, body, {"argv": ["--mode", "deep"]})
    assert "## Arguments" not in prompt
    assert expected in prompt
    assert prompt.count("deep") == 1


@pytest.mark.parametrize("action_args", [{"argv": []}, {}])
def test_empty_argv_has_no_arguments_section(
    tmp_path: Path, action_args: dict[str, Any]
) -> None:
    prompt = _prompt(tmp_path, "Do the task.", action_args)
    assert "## Arguments" not in prompt


def test_chained_job_orders_arguments_before_upstream(tmp_path: Path) -> None:
    upstream = "UPSTREAM-TEXT-42"
    prompt = _prompt(
        tmp_path, "Do the task.", {"argv": ["--mode", "deep"]}, upstream_output=upstream
    )
    assert prompt.count("## Arguments") == 1
    assert prompt.count("## Upstream output") == 1
    assert prompt.index("## Arguments") < prompt.index("## Upstream output")
    assert prompt.count(upstream) == 1
    assert prompt.count("--mode deep") == 1


def test_positional_only_body_still_gets_upstream_section(tmp_path: Path) -> None:
    prompt = _prompt(
        tmp_path, "Mode is $1.", {"argv": ["--mode", "deep"]}, upstream_output="UP"
    )
    assert "## Arguments" not in prompt
    assert prompt.count("## Upstream output") == 1


def test_fanout_suffix_comes_after_arguments_section(tmp_path: Path) -> None:
    prompt = _prompt(
        tmp_path, "Do the task.", {"argv": ["--mode", "deep"], "enable_fanout": True}
    )
    section = arguments_section("--mode deep")
    suffix = fanout_prompt_suffix(None)
    assert prompt.endswith(section + suffix)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("use $ARGUMENTS", True),
        ("first $0", True),
        ("twelfth $12", True),
        ("persona $PERSONA", False),
        ("plain text", False),
    ],
)
def test_has_any_arguments_placeholder(body: str, expected: bool) -> None:
    assert has_any_arguments_placeholder(body) is expected


def test_arguments_section() -> None:
    assert arguments_section("x") == "\n\n## Arguments\n\nx"
