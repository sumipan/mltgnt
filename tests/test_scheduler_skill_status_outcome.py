"""run_skill status handling driven through faked ghdag task results."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import mltgnt.config
from mltgnt.scheduler.actions.skill import run_skill
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import ProducesSpec, SkillMeta
from mltgnt.skill.outcome import Outcome

TASK_UUID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.delenv("REPO_ROOT", raising=False)


@pytest.fixture
def replies(monkeypatch):
    """Queue of bodies the faked ``wait_result`` answers with, in call order."""
    queue: list[str] = []
    line = json.dumps({"uuid": TASK_UUID, "engine": "claude"})
    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", lambda self, *a, **k: [line])

    def _wait(*_a, **_k):
        return SimpleNamespace(
            outcome="success",
            final_body=queue.pop(0),
            reply=None,
            output_tail="",
            done="",
            stderr_path=None,
            resumed=False,
        )

    monkeypatch.setattr("ghdag.pipeline.wait_result", _wait)
    return queue


def _meta(tmp_path: Path, *, script: bool) -> SkillMeta:
    d = tmp_path / "skills" / "demo"
    d.mkdir(parents=True)
    path = d / "SKILL.md"
    path.write_text((
            "---\nname: demo\ndescription: demo\nskill_io: v1\n"
            "produces:\n  status_markers: [DONE]\n---\nDo the thing.\n"
        ), encoding="utf-8")
    return SkillMeta(
        name="demo",
        description="demo",
        argument_hint="",
        model=None,
        path=path,
        skill_io="v1",
        produces=ProducesSpec(status_markers=["DONE"]),
        run=("echo",) if script else (),
    )


def _run(tmp_path: Path, script: bool) -> Outcome:
    meta = _meta(tmp_path, script=script)
    persona_dir = tmp_path / "personas"
    persona_dir.mkdir()
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    job = ScheduleJob(
        id="j1",
        mode="interval",
        action="skill",
        notify="none",
        timezone="UTC",
        timeout_seconds=5,
        action_args={"skill": "demo", "engine": "claude"},
    )
    return run_skill(
        job,
        persona_dir=persona_dir,
        skill_registry={"demo": meta},
        default_tz="UTC",
        repo_root=repo_root,
    )


@pytest.mark.parametrize("script", [False, True])
@pytest.mark.parametrize(
    "reply,expected",
    [
        ("report\nPIPELINE_STATUS: DONE", Outcome.ok("report", status="DONE")),
        ("report\nPIPELINE_STATUS: SKIPPED", Outcome.skipped("SKIPPED")),
        (
            "report\nPIPELINE_STATUS: INVALID_STATE",
            Outcome.failed("INVALID_STATE", "report"),
        ),
    ],
)
def test_accepted_and_reserved(tmp_path, replies, script, reply, expected):
    replies.append(reply)
    assert _run(tmp_path, script) == expected


def test_llm_unknown_status_repaired(tmp_path, replies):
    replies.extend(["report\nPIPELINE_STATUS: FOO", "PIPELINE_STATUS: DONE"])
    assert _run(tmp_path, False) == Outcome.ok("report", status="DONE")


def test_llm_unknown_status_not_repaired(tmp_path, replies):
    replies.extend(["report\nPIPELINE_STATUS: FOO", "PIPELINE_STATUS: BAR"])
    assert _run(tmp_path, False) == Outcome.failed(
        "CONTRACT_VIOLATION", "report\nPIPELINE_STATUS: BAR\nP4: unknown status BAR"
    )


def test_script_unknown_status(tmp_path, replies):
    replies.append("report\nPIPELINE_STATUS: FOO")
    assert _run(tmp_path, True) == Outcome.failed(
        "CONTRACT_VIOLATION", "report\nPIPELINE_STATUS: FOO\nP4: unknown status FOO"
    )


def test_script_missing_status(tmp_path, replies):
    replies.append("report")
    assert _run(tmp_path, True) == Outcome.failed(
        "CONTRACT_VIOLATION", "report\nP3: status line missing"
    )


def test_llm_missing_status_repaired(tmp_path, replies):
    replies.extend(["report", "PIPELINE_STATUS: DONE"])
    assert _run(tmp_path, False) == Outcome.ok("report", status="DONE")
