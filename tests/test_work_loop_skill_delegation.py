"""run_work_loop guards, the run_skill tool and GhdagSkillRunner."""
from __future__ import annotations

import json

import pytest

import mltgnt.config
from mltgnt.agent import WorkLoopConfig, WorkLoopStatus, run_work_loop
from mltgnt.agent.work_loop import GhdagSkillRunner, make_skill_tool
from mltgnt.persona.loader import load as load_persona
from mltgnt.skill.models import SkillMeta
from mltgnt.skill.outcome import Outcome

PLAN = json.dumps({"items": [{"id": "1", "title": "Read"}, {"id": "2", "title": "Done"}]})
FINISH = json.dumps({"tool": "finish", "args": {"message": "ok"}})


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.delenv("REPO_ROOT", raising=False)


def _call(tool: str, **args) -> str:
    return json.dumps({"tool": tool, "args": args})


class ScriptedLLM:
    def __init__(self, replies):
        self._replies = list(replies)
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, prompt, *, tool_result=None):
        self.calls.append((prompt, tool_result))
        return self._replies.pop(0)


def test_repeat_guard_blocks_third_identical_call():
    same = _call("read", p="a")
    llm = ScriptedLLM([PLAN, same, same, same, FINISH])
    calls: list[tuple[str, dict]] = []

    def tools(name, args):
        calls.append((name, args))
        return "content"

    outcome = run_work_loop(
        "order", llm_call=llm, tools=tools, cfg=WorkLoopConfig(max_reflexions=10)
    )

    assert outcome.status is WorkLoopStatus.IMPL_DONE
    assert calls == [("read", {"p": "a"})] * 2
    assert outcome.trace is not None and len(outcome.trace) == 3
    assert outcome.trace[2]["result"].startswith("[ERROR]")
    assert not outcome.trace[1]["result"].startswith("[ERROR]")


def test_max_iterations_blocks_with_plan():
    llm = ScriptedLLM([PLAN, _call("read", p="a"), _call("read", p="b")])
    outcome = run_work_loop(
        "order",
        llm_call=llm,
        tools=lambda n, a: "content",
        cfg=WorkLoopConfig(max_iterations=2, max_reflexions=10),
    )

    assert outcome.status is WorkLoopStatus.BLOCKED
    assert outcome.reason == "max_iterations"
    assert outcome.plan is not None
    assert [i.id for i in outcome.plan.items] == ["1", "2"]


class RecordingSkillRunner:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls: list[tuple[str, str, str | None]] = []

    def __call__(self, skill_name, arguments, *, parent_correlation_id):
        self.calls.append((skill_name, arguments, parent_correlation_id))
        return self.outcome


def _skill_tool(runner):
    passed: list[tuple[str, dict]] = []

    def tools(name, args):
        passed.append((name, args))
        return "plain"

    tool = make_skill_tool(
        tools, runner, allowed=frozenset({"demo"}), parent_correlation_id="cid"
    )
    return tool, passed


@pytest.mark.parametrize("args", [{}, {"skill": 3}, {"skill": "other"}])
def test_run_skill_rejects_bad_requests(args):
    runner = RecordingSkillRunner(Outcome.ok("B"))
    tool, _ = _skill_tool(runner)

    assert tool("run_skill", args).startswith("[ERROR]")
    assert runner.calls == []


def test_run_skill_calls_runner_and_returns_body():
    runner = RecordingSkillRunner(Outcome.ok("B"))
    tool, _ = _skill_tool(runner)

    assert tool("run_skill", {"skill": "demo", "arguments": "x y"}) == "B"
    assert runner.calls == [("demo", "x y", "cid")]


def test_run_skill_skipped_outcome():
    tool, _ = _skill_tool(RecordingSkillRunner(Outcome.skipped("NOOP")))
    text = tool("run_skill", {"skill": "demo"})
    assert "skipped" in text and "NOOP" in text


def test_run_skill_failed_outcome():
    tool, _ = _skill_tool(RecordingSkillRunner(Outcome.failed("E_X", "why")))
    text = tool("run_skill", {"skill": "demo"})
    assert text.startswith("[ERROR]") and "E_X" in text and "why" in text


def test_other_tools_pass_through():
    runner = RecordingSkillRunner(Outcome.ok("B"))
    tool, passed = _skill_tool(runner)

    assert tool("read", {"p": "a"}) == "plain"
    assert passed == [("read", {"p": "a"})]
    assert runner.calls == []


def _ghdag_runner(tmp_path, enqueue):
    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    path = skill_dir / "SKILL.md"
    path.write_text(
        "---\nname: demo\ndescription: demo\n---\nSKILLBODY args=$ARGUMENTS\n",
        encoding="utf-8",
    )
    meta = SkillMeta(
        name="demo", description="demo", argument_hint="", model=None, path=path
    )
    persona_path = tmp_path / "tester.md"
    persona_path.write_text(
        "---\npersona:\n  name: tester\n---\n\n## Background\nA tester.\n",
        encoding="utf-8",
    )
    jobs, done = tmp_path / "jobs", tmp_path / "done"
    runner = GhdagSkillRunner(
        {"demo": meta},
        load_persona(persona_path),
        engine="claude",
        model=None,
        jobs_dir=jobs,
        exec_done_dir=done,
        timeout=7.0,
        permission_by_skill={"demo": None},
        enqueue=enqueue,
    )
    return runner, jobs, done


def test_ghdag_runner_enqueues_known_skill(tmp_path):
    returned = Outcome.ok("done")
    seen: list[dict] = []

    def enqueue(**kwargs):
        seen.append(kwargs)
        return returned

    runner, jobs, done = _ghdag_runner(tmp_path, enqueue)
    result = runner("demo", "hello world", parent_correlation_id="cid")

    assert result is returned
    assert len(seen) == 1
    kw = seen[0]
    assert "SKILLBODY args=hello world" in kw["prompt"]
    assert kw["engine"] == "claude"
    assert kw["jobs_dir"] == jobs
    assert kw["exec_done_dir"] == done
    assert kw["timeout"] == 7.0
    assert kw["parent_correlation_id"] == "cid"


def test_ghdag_runner_unknown_skill_fails_without_enqueue(tmp_path):
    seen: list[dict] = []
    runner, _, _ = _ghdag_runner(tmp_path, lambda **kw: seen.append(kw))

    result = runner("missing", "x", parent_correlation_id=None)

    assert result.outcome == "failed" and result.code == "USAGE_ERROR"
    assert seen == []
