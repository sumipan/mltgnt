"""run_skill write audit, declaration handling and upstream file, with faked ghdag tasks."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest

import mltgnt.config
from mltgnt.scheduler.actions.skill import run_approved_declaration, run_skill
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.declarations import DeclaredLine
from mltgnt.skill.models import Declaration, ProducesSpec, SideEffectsSpec, SkillMeta
from mltgnt.skill.outcome import Outcome

TASK_UUID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"


class Harness:
    """Ordered reply queue plus the recorded enqueue calls."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.replies: list[str] = []
        self.enqueued: list[str] = []
        self.on_wait: Callable[[], None] | None = None
        self.outcomes: list[str] = []

    def reply(self, *bodies: str) -> None:
        self.replies.extend(bodies)

    def handler(self, text: str) -> str:
        return json.dumps({"text": text})


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.delenv("REPO_ROOT", raising=False)


@pytest.fixture
def repo_root(tmp_path) -> Path:
    root = tmp_path / "repo"
    (root / "jobs").mkdir(parents=True)
    return root


@pytest.fixture
def h(monkeypatch, repo_root) -> Harness:
    harness = Harness(repo_root)
    line = json.dumps({"uuid": TASK_UUID, "engine": "claude"})

    def _enqueue(self, *a, **k):
        harness.enqueued.append(repr((a, k)))
        return [line]

    def _wait(*_a, **_k):
        if harness.on_wait is not None:
            harness.on_wait()
        body = harness.replies.pop(0)
        outcome = harness.outcomes.pop(0) if harness.outcomes else "success"
        return SimpleNamespace(
            outcome=outcome,
            final_body=body,
            reply=None,
            output_tail="",
            done="",
            stderr_path=None,
            resumed=False,
        )

    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", _enqueue)
    monkeypatch.setattr("ghdag.pipeline.wait_result", _wait)
    return harness


def _meta(
    tmp_path: Path,
    *,
    script: bool = False,
    writes: list[str] | None = None,
    declarations: list[Declaration] | None = None,
) -> SkillMeta:
    d = tmp_path / "skills" / "demo"
    d.mkdir(parents=True, exist_ok=True)
    path = d / "SKILL.md"
    path.write_text(
        "---\nname: demo\ndescription: demo\n---\nDo the thing.\n", encoding="utf-8"
    )
    return SkillMeta(
        name="demo",
        description="demo",
        argument_hint="",
        model=None,
        path=path,
        skill_io="v1",
        produces=ProducesSpec(status_markers=["DONE"]),
        side_effects=SideEffectsSpec(writes=writes) if writes is not None else None,
        declarations=declarations or [],
        run=("echo",) if script else (),
    )


def _job(**kw) -> ScheduleJob:
    return ScheduleJob(
        id="j1",
        mode="interval",
        action="skill",
        notify="none",
        timezone="UTC",
        timeout_seconds=5,
        action_args={"skill": "demo", "engine": "claude"},
        **kw,
    )


def _run(tmp_path, repo_root, meta, *, job=None, **kw) -> Outcome:
    persona_dir = tmp_path / "personas"
    persona_dir.mkdir(exist_ok=True)
    return run_skill(
        job or _job(),
        persona_dir=persona_dir,
        skill_registry={"demo": meta},
        default_tz="UTC",
        repo_root=repo_root,
        **kw,
    )


def _audit(repo_root: Path, event: str) -> list[dict]:
    assert not (repo_root / "jobs" / "audit.jsonl").exists()
    path = repo_root / "jobs" / "mltgnt-records.jsonl"
    if not path.exists():
        return []
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    return [r for r in records if r.get("event_type") == event]


def _decl(name: str, **kw) -> Declaration:
    kw.setdefault("run", ("echo", name.lower()))
    return Declaration(name=name, **kw)


DONE = "\nPIPELINE_STATUS: DONE"


# 1. write audit


def _write_file(root: Path, rel: str, text: str = "x") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def test_write_audit_reports_uncovered_writes(tmp_path, repo_root, h):
    def act():
        _write_file(repo_root, "out/a.md")
        _write_file(repo_root, "out/b.txt")

    h.on_wait = act
    h.reply("report" + DONE)
    out = _run(tmp_path, repo_root, _meta(tmp_path, writes=["out/*.md"]))
    assert out.outcome == "ok"
    (rec,) = _audit(repo_root, "side_effect_audit")
    assert sorted(rec["actual_writes"]) == ["out/a.md", "out/b.txt"]
    assert rec["declared_writes"] == ["out/*.md"]
    assert rec["all_declared_covered"] is False


def test_write_audit_covered(tmp_path, repo_root, h):
    h.on_wait = lambda: _write_file(repo_root, "out/a.md")
    h.reply("report" + DONE)
    _run(tmp_path, repo_root, _meta(tmp_path, writes=["out/*.md"]))
    (rec,) = _audit(repo_root, "side_effect_audit")
    assert rec["actual_writes"] == ["out/a.md"]
    assert rec["all_declared_covered"] is True


def test_write_audit_detects_modified_file(tmp_path, repo_root, h):
    import os

    _write_file(repo_root, "out/a.md", "old")
    _write_file(repo_root, "out/keep.md", "same")
    p = repo_root / "out" / "a.md"

    def act():
        p.write_text("new", encoding="utf-8")
        os.utime(p, (1, 1))

    h.on_wait = act
    h.reply("report" + DONE)
    _run(tmp_path, repo_root, _meta(tmp_path, writes=["out/*.md"]))
    (rec,) = _audit(repo_root, "side_effect_audit")
    assert rec["actual_writes"] == ["out/a.md"]


def test_no_audit_without_declared_writes(tmp_path, repo_root, h):
    h.reply("report" + DONE)
    _run(tmp_path, repo_root, _meta(tmp_path))
    assert _audit(repo_root, "side_effect_audit") == []


# 2. skipped patterns


def test_snapshot_skipped_reasons(tmp_path, repo_root, h):
    patterns = ["/abs/*", "~/x/*", "$HOME/*", "../outside/*"]
    h.reply("report" + DONE)
    _run(tmp_path, repo_root, _meta(tmp_path, writes=patterns))
    (rec,) = _audit(repo_root, "side_effect_audit")
    skipped = rec["snapshot_skipped"]
    assert skipped == [
        {"pattern": "/abs/*", "reason": "absolute_path"},
        {"pattern": "~/x/*", "reason": "absolute_path"},
        {"pattern": "$HOME/*", "reason": "variable"},
        {"pattern": "../outside/*", "reason": "outside_repo_root"},
    ]


# 3. run declarations


def _two_decls() -> list[Declaration]:
    return [_decl("FIRST"), _decl("SECOND")]


def test_run_declarations_in_order(tmp_path, repo_root, h):
    h.reply("report\nFIRST\nSECOND" + DONE, h.handler(""), h.handler(""))
    out = _run(tmp_path, repo_root, _meta(tmp_path, declarations=_two_decls()))
    assert out.outcome == "ok"
    assert out.body == "report"
    assert len(h.enqueued) == 3
    assert "first" in h.enqueued[1]
    assert "second" in h.enqueued[2]


def test_failed_declaration_stops_run(tmp_path, repo_root, h):
    h.reply("report\nFIRST\nSECOND" + DONE, "not json at all")
    out = _run(tmp_path, repo_root, _meta(tmp_path, declarations=_two_decls()))
    assert out.outcome == "failed"
    assert out.code == "DECLARATION_FAILED"
    assert "FIRST" in out.detail
    assert len(h.enqueued) == 2
    assert "second" not in h.enqueued[1]


# 4. approval


def _approval_meta(tmp_path) -> SkillMeta:
    return _meta(tmp_path, declarations=[_decl("PUBLISH", approval=True)])


def test_approval_default_not_run(tmp_path, repo_root, h):
    h.reply("report\nPUBLISH" + DONE)
    out = _run(tmp_path, repo_root, _approval_meta(tmp_path))
    assert out.outcome == "ok"
    assert "PUBLISH: not run (approval required)" in out.body
    assert len(h.enqueued) == 1
    (rec,) = _audit(repo_root, "declaration_needs_approval")
    assert rec["declaration"] == "PUBLISH"
    assert rec["skill_name"] == "demo"
    assert rec["job_id"] == "j1"


def test_approval_keep_lines_then_run_approved(tmp_path, repo_root, h):
    h.reply("report\nPUBLISH" + DONE)
    out = _run(tmp_path, repo_root, _approval_meta(tmp_path), keep_approval_lines=True)
    assert out.outcome == "ok"
    assert "approval required" not in out.body
    assert len(out.declarations) == 1
    line = out.declarations[0]
    assert isinstance(line, DeclaredLine)
    assert line.declaration.name == "PUBLISH"
    assert _audit(repo_root, "declaration_needs_approval") == []
    assert len(h.enqueued) == 1

    h.reply(h.handler("published"))
    res = run_approved_declaration(
        _job(),
        line,
        idempotency_key="approved:1",
        repo_root=repo_root,
        default_tz="UTC",
    )
    assert res.status == "done"
    assert res.text == "published"
    assert len(h.enqueued) == 2
    assert "publish" in h.enqueued[1]


def test_run_approved_declaration_context_failure(tmp_path, repo_root, h):
    h.reply("report\nPUBLISH" + DONE)
    out = _run(tmp_path, repo_root, _approval_meta(tmp_path), keep_approval_lines=True)

    def boom(job, fired_at):
        raise RuntimeError("no ctx")

    res = run_approved_declaration(
        _job(),
        out.declarations[0],
        idempotency_key="approved:2",
        repo_root=repo_root,
        default_tz="UTC",
        declaration_context=boom,
    )
    assert res.status == "failed"
    assert "declaration_context failed" in res.detail
    assert len(h.enqueued) == 1


# 5. unreadable and returned text


def test_unreadable_payload(tmp_path, repo_root, h):
    meta = _meta(tmp_path, declarations=[_decl("LOAD", payload="json")])
    h.reply("report\nLOAD: not json" + DONE)
    out = _run(tmp_path, repo_root, meta)
    assert out.outcome == "ok"
    assert "LOAD: unreadable payload" in out.body
    assert len(h.enqueued) == 1


def test_handler_text_appended(tmp_path, repo_root, h):
    meta = _meta(tmp_path, declarations=[_decl("FIRST")])
    h.reply("report\nFIRST" + DONE, h.handler("handler says hi"))
    out = _run(tmp_path, repo_root, meta)
    assert out.body == "report\n\nhandler says hi"


# 6. context errors


@pytest.mark.parametrize("script", [False, True])
def test_context_callback_raises(tmp_path, repo_root, h, script):
    def boom(job, fired_at):
        raise RuntimeError("kaput\nsecond line")

    meta = _meta(tmp_path, script=script, declarations=[_decl("FIRST")])
    out = _run(tmp_path, repo_root, meta, declaration_context=boom)
    assert out.outcome == "failed"
    assert out.code == "USAGE_ERROR"
    assert "declaration_context failed: kaput" in out.detail
    assert "second line" not in out.detail
    assert h.enqueued == []


@pytest.mark.parametrize("script", [False, True])
def test_context_callback_non_dict(tmp_path, repo_root, h, script):
    meta = _meta(tmp_path, script=script, declarations=[_decl("FIRST")])
    out = _run(tmp_path, repo_root, meta, declaration_context=lambda j, t: ["x"])
    assert out.outcome == "failed"
    assert out.code == "USAGE_ERROR"
    assert "must return dict" in out.detail
    assert h.enqueued == []


@pytest.mark.parametrize("script", [False, True])
def test_missing_needs_key(tmp_path, repo_root, h, script):
    meta = _meta(
        tmp_path, script=script, declarations=[_decl("FIRST", needs=("secret_key",))]
    )
    out = _run(tmp_path, repo_root, meta)
    assert out.outcome == "failed"
    assert out.code == "USAGE_ERROR"
    assert "secret_key" in out.detail
    assert h.enqueued == []


def test_needs_key_provided_by_callback(tmp_path, repo_root, h):
    meta = _meta(tmp_path, declarations=[_decl("FIRST", needs=("secret_key",))])
    h.reply("report\nFIRST" + DONE, h.handler("ok"))
    out = _run(
        tmp_path, repo_root, meta, declaration_context=lambda j, t: {"secret_key": 1}
    )
    assert out.outcome == "ok"
    assert len(h.enqueued) == 2
    ctx = json.loads(next((repo_root / "jobs" / "declarations").glob("*.json")).read_text())
    assert ctx["context"]["secret_key"] == 1
    assert ctx["context"]["job_id"] == "j1"


# 7. upstream file


def test_upstream_file_written(tmp_path, repo_root, h):
    h.reply("report" + DONE)
    out = _run(
        tmp_path, repo_root, _meta(tmp_path, script=True), job=_job(upstream_output="hello")
    )
    assert out.outcome == "ok"
    files = list((repo_root / "jobs" / "upstream").iterdir())
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8") == "hello"
    assert files[0].name.startswith("j1-")
    assert "MLTGNT_UPSTREAM_FILE=" in h.enqueued[0]
    assert str(files[0]) in h.enqueued[0]


def test_upstream_blank_not_written(tmp_path, repo_root, h):
    h.reply("report" + DONE)
    _run(
        tmp_path, repo_root, _meta(tmp_path, script=True), job=_job(upstream_output="   ")
    )
    assert not (repo_root / "jobs" / "upstream").exists()
    assert "MLTGNT_UPSTREAM_FILE" not in h.enqueued[0]


# 7. run-less unreadable lines


def test_runless_unreadable_reply_line_reported(tmp_path, repo_root, h):
    meta = _meta(tmp_path, declarations=[_decl("LOAD", payload="json", run=())])
    h.reply("report\nLOAD: not json" + DONE)
    out = _run(tmp_path, repo_root, meta)
    assert out.outcome == "ok"
    assert out.body == "report\n\nLOAD: unreadable payload"
    assert out.declarations == ()


def test_runless_unreadable_handler_line_reported(tmp_path, repo_root, h):
    meta = _meta(
        tmp_path,
        declarations=[_decl("FIRST"), _decl("LOAD", payload="json", run=())],
    )
    h.reply("report\nFIRST" + DONE, h.handler("handler says\nLOAD: not json"))
    out = _run(tmp_path, repo_root, meta)
    assert out.outcome == "ok"
    assert "LOAD: unreadable payload" in out.body
    assert "LOAD: not json" not in out.body
    assert out.declarations == ()
