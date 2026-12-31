"""Scheduler skill action: action_args.persona_weight."""
from __future__ import annotations

import dataclasses
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import mltgnt.config
from mltgnt.config import HostRoots, get_language_pack, set_language_pack
from mltgnt.interfaces.types import ChatInput, Message
from mltgnt.persona import load_persona
from mltgnt.scheduler.actions.skill import (
    _prepare_llm_skill_run,
    _SkillPersonaContext,
    run_skill,
)
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill import discover, load
from mltgnt.skill import runner as skill_runner

SKILL = "weighty"
FULL = (
    "## Background\nBGTEXT\n\n## Values\nVALTEXT\n\n## Reaction patterns\nRPTEXT\n\n"
    "## Tone\nTONETEXT\n\n## Output format\nOUTTEXT\n\n## Light\nLIGHTTEXT\n"
)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.delenv("REPO_ROOT", raising=False)
    pack = get_language_pack()
    yield
    set_language_pack(pack)


@pytest.fixture
def enqueued(monkeypatch) -> list[Any]:
    steps: list[Any] = []

    def _enqueue(self, new_steps, *a, **k):
        steps.extend(new_steps)
        return [json.dumps({"uuid": "cccccccc-cccc-4ccc-8ccc-cccccccccccc", "engine": "claude"})]

    def _wait(*_a, **_k):
        return SimpleNamespace(
            outcome="success", final_body="ok", reply=None, output_tail="",
            done="", stderr_path=None, resumed=False,
        )

    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", _enqueue)
    monkeypatch.setattr("ghdag.pipeline.wait_result", _wait)
    return steps


def _skill(tmp_path: Path, extra_front: str = ""):
    d = tmp_path / "skills" / SKILL
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {SKILL}\ndescription: weight test\n{extra_front}---\nDo the thing.\n",
        encoding="utf-8",
    )
    return discover([tmp_path / "skills"])[SKILL]


def _persona(tmp_path: Path, body: str, name: str = "pw", extra_ops: str = ""):
    pdir = tmp_path / "personas"
    pdir.mkdir(exist_ok=True)
    (pdir / f"{name}.md").write_text(
        f"---\npersona:\n  name: {name}\nops:\n{extra_ops or '  engine: codex'}\n---\n{body}",
        encoding="utf-8",
    )
    return pdir, load_persona(name, persona_dir=pdir)


def _job(**args) -> ScheduleJob:
    return ScheduleJob(
        id="job-w", mode="interval", action="skill", notify="none", timezone="UTC",
        timeout_seconds=5,
        action_args={"skill": SKILL, "enforce_status_markers": False, **args},
    )


def _prompt(tmp_path, persona, **args) -> str:
    meta = _skill(tmp_path)
    job = _job(**args)
    ctx = _SkillPersonaContext(persona, "claude", None, persona.name, persona.name)
    prep, err = _prepare_llm_skill_run(
        job, meta=meta, skill_name=SKILL, aa=job.action_args, persona_ctx=ctx,
        repo_root=tmp_path, default_tz="UTC", declaration_context=None,
    )
    assert prep is not None, err
    return prep.prompt


def _norm(text: str) -> str:
    return re.sub(r"Current datetime:[^\n]*", "Current datetime: X", text)


def _run(tmp_path, pdir, **args):
    return run_skill(
        _job(**args), persona_dir=pdir, skill_registry={SKILL: _skill(tmp_path)},
        default_tz="UTC", repo_root=tmp_path,
    )


def test_default_prompt_unchanged(tmp_path):
    for body in (FULL, FULL + "\n## Extra\nEXTRATEXT\n"):
        _, p = _persona(tmp_path, body)
        got = _prompt(tmp_path, p)
        meta = _skill(tmp_path)
        instr = skill_runner.run(
            load(meta), None, "", ChatInput(source="s", session_key="k", messages=[Message(role="user", content="")])
        ).chat_input.messages[0]["content"]
        assert "--- User instruction ---" in got
        assert _norm(got) == _norm(p.format_prompt(instr))


def test_light_only_light_section(tmp_path):
    _, p = _persona(tmp_path, FULL + "\n## Extra\nEXTRATEXT\n")
    got = _prompt(tmp_path, p, persona_weight="light")
    assert "## Light\n\nLIGHTTEXT" in got
    for t in ("BGTEXT", "VALTEXT", "TONETEXT", "OUTTEXT", "EXTRATEXT"):
        assert t not in got
    assert got.startswith("You are the following character")
    assert "--- User instruction ---\n\nDo the thing." in got


def test_light_keeps_datetime_prefix(tmp_path):
    _, p = _persona(tmp_path, FULL)
    p.register_prompt_filter("extra", lambda prefix, ctx: prefix + "FILTERPREFIX\n\n")
    got = _prompt(tmp_path, p, persona_weight="light")
    assert "Current datetime:" in got
    assert got.index("You are the following") < got.index("FILTERPREFIX") < got.index("## Light")


def test_alias_heading(tmp_path):
    pack = dataclasses.replace(
        get_language_pack(), persona_section_aliases={"Karui": "Light", "Omoi": "Background"}
    )
    set_language_pack(pack)
    _, p = _persona(tmp_path, "## Omoi\nBGTEXT\n\n## Karui\nLOCALLIGHT\n")
    got = _prompt(tmp_path, p, persona_weight="light")
    assert "LOCALLIGHT" in got and "BGTEXT" not in got


@pytest.mark.parametrize("body", ["## Background\nBGTEXT\n", "## Background\nBGTEXT\n\n## Light\n   \n"])
def test_light_fallback_warns_once(tmp_path, caplog, body):
    _, p = _persona(tmp_path, body, name="pwfall")
    base = _prompt(tmp_path, p)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        got = _prompt(tmp_path, p, persona_weight="light")
    warns = [r for r in caplog.records if r.levelno == logging.WARNING and "pwfall" in r.getMessage()]
    assert len(warns) == 1
    assert _norm(got) == _norm(base)
    assert "BGTEXT" in got


@pytest.mark.parametrize("bad", ["heavy", 1])
def test_invalid_value(tmp_path, enqueued, bad):
    pdir, _ = _persona(tmp_path, FULL)
    out = _run(tmp_path, pdir, persona="pw", persona_weight=bad)
    assert out.code == "USAGE_ERROR"
    assert "job-w" in out.detail and "persona_weight" in out.detail and "'light'" in out.detail
    assert enqueued == []


def test_light_without_persona(tmp_path, enqueued):
    out = _run(tmp_path, tmp_path / "personas", persona_weight="light")
    assert out.code == "USAGE_ERROR"
    assert "job-w" in out.detail and "persona_weight" in out.detail
    assert enqueued == []


def test_light_on_script_skill(tmp_path, enqueued):
    d = tmp_path / "skills" / SKILL
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {SKILL}\ndescription: d\nrun: [echo, hi]\n---\nbody\n", encoding="utf-8"
    )
    meta = discover([tmp_path / "skills"])[SKILL]
    out = run_skill(
        _job(persona_weight="light"), persona_dir=tmp_path / "personas",
        skill_registry={SKILL: meta}, default_tz="UTC", repo_root=tmp_path,
    )
    assert out.code == "USAGE_ERROR"
    assert "job-w" in out.detail and "persona_weight" in out.detail
    assert enqueued == []


def test_engine_and_model_same(tmp_path, enqueued, monkeypatch):
    (tmp_path / "repo" / "jobs").mkdir(parents=True)
    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    monkeypatch.setattr(mltgnt.config, "_host_roots", HostRoots(notes=notes, host=host))
    pdir, _ = _persona(
        tmp_path, FULL, extra_ops=f"  engine: claude\n  model: m1\n  skills: [{SKILL}]"
    )
    seen = []
    for args in ({}, {"persona_weight": "light"}):
        enqueued.clear()
        out = run_skill(
            _job(persona="pw", **args), persona_dir=pdir,
            skill_registry={SKILL: _skill(tmp_path)}, default_tz="UTC",
            repo_root=tmp_path / "repo",
        )
        assert out.outcome == "ok", out
        seen.append([(s.engine, s.model, repr(s.permission)) for s in enqueued])
    assert seen[0] == seen[1] and seen[0][0][:2] == ("claude", "m1")
    assert seen[0][0][2] != "None"


class _NoKw:
    name = "nokw"

    def format_prompt(self, instruction):
        return "SYS:" + instruction


def test_run_plain_persona(tmp_path):
    ci = ChatInput(source="s", session_key="k", messages=[Message(role="user", content="hi")])
    res = skill_runner.run(load(_skill(tmp_path)), _NoKw(), "", ci)
    sys_msg = next(m for m in res.chat_input.messages if m["role"] == "system")["content"]
    assert sys_msg == _NoKw().format_prompt("Do the thing.\n")


def test_run_invalid_weight_raises(tmp_path):
    ci = ChatInput(source="s", session_key="k", messages=[Message(role="user", content="hi")])
    with pytest.raises(ValueError, match="persona_weight"):
        skill_runner.run(load(_skill(tmp_path)), _NoKw(), "", ci, persona_weight="heavy")
