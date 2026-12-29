"""Resume of approved chat questions after a stopped run."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pytest
from ghdag.io import file_lock

from mltgnt.config.language import get_language_pack
from mltgnt.media._core.types import MediaReaction
from mltgnt.skill import chat_approval as ca
from mltgnt.skill.chat_approval import (
    CHAT_APPROVAL_LIFETIME,
    _idempotency_key,
    _load_run,
    _RunRecord,
    _save_run,
    chat_approval_reaction_hook,
    chat_approval_store,
    post_approval_ask,
    resume_approved_asks,
)
from mltgnt.skill.declarations import DeclaredLine, DeclarationResult
from mltgnt.skill.models import Declaration, SkillMeta



NOW = datetime(2025, 6, 15, 12, 0, tzinfo=UTC)
LANG = get_language_pack()


@dataclass
class FakeClient:
    posts: list = field(default_factory=list)
    n: int = 0

    def post(self, text, space, thread, *, extra=None):
        self.n += 1
        self.posts.append((text, space, thread))
        return f"{space}:{self.n}"

    def react(self, message_id, name):
        return True

    def update(self, message_id, text):
        pass


def _decl(name="SEND_IT", **kw):
    base = dict(name=name, run=("true",), payload="text", approval=True)
    base.update(kw)
    return Declaration(**base)


def _skills(tmp_path, decls=None):
    d = tmp_path / "skills" / "mail"
    d.mkdir(parents=True, exist_ok=True)
    decls = decls if decls is not None else [_decl(), _decl("SEND_TOO")]
    return {
        "mail": SkillMeta(
            name="mail", description="", argument_hint="", model=None,
            path=d / "SKILL.md", run=(), declarations=list(decls),
        )
    }


def _post(client, tmp_path, names=("SEND_IT",), **kw):
    lines = [
        DeclaredLine(skill="mail", skill_dir=tmp_path, declaration=_decl(n),
                     payload=f"to {n}", raw="")
        for n in names
    ]
    args = dict(
        space="sp", thread="t1", body="Hello\n", lines=lines,
        context={"k": "v"}, audience=["u1"], now=NOW,
    )
    args.update(kw)
    return post_approval_ask(client, chat_approval_store(tmp_path / "state"), **args)


def _react(post, name="white_check_mark", author="u1"):
    return MediaReaction(space_id="sp", message_id=post.message_id, name=name, author=author)

NAMES = ("A", "B", "C")


class Stop(BaseException):
    pass


def _setup(tmp_path, monkeypatch, *, stop_at=2, detail=None, **decl_kw):
    client = FakeClient()
    post = _post(client, tmp_path, names=NAMES)
    skills = _skills(tmp_path, [_decl(n, **decl_kw) for n in NAMES])
    calls = []
    state = {"stop": True}

    def fake(line, **kw):
        name = line.declaration.name
        calls.append((name, kw["idempotency_key"]))
        if state["stop"] and name == NAMES[stop_at]:
            raise Stop()
        if state["stop"] is False and detail and name == NAMES[stop_at]:
            return DeclarationResult(status="failed", detail=detail)
        return DeclarationResult(status="done", text=f"ok {name}")

    monkeypatch.setattr(ca, "run_declaration", fake)
    hook = chat_approval_reaction_hook(
        tmp_path / "state", client, skills=skills, jobs_dir=tmp_path,
        exec_done_dir=tmp_path, clock=lambda: NOW + timedelta(minutes=1),
        runner=lambda fn: fn(),
    )
    with pytest.raises(Stop):
        hook(_react(post))
    state["stop"] = False
    calls.clear()
    return client, post, skills, calls


def _resume(tmp_path, client, skills, now=None, **kw):
    when = now or NOW + timedelta(minutes=5)
    return resume_approved_asks(
        tmp_path / "state", client, skills=skills, jobs_dir=tmp_path,
        exec_done_dir=tmp_path, clock=lambda: when, runner=lambda fn: fn(), **kw,
    )


def test_resume_runs_only_the_unfinished_line(tmp_path, monkeypatch):
    client, post, skills, calls = _setup(tmp_path, monkeypatch)
    before = len(client.posts)
    assert _resume(tmp_path, client, skills) == (post.message_id,)
    assert calls == [("C", _idempotency_key(post.message_id, 2))]
    assert len(client.posts) == before + 1
    text = client.posts[-1][0]
    assert all(f"ok {n}" in text for n in NAMES)
    assert _resume(tmp_path, client, skills) == ()
    assert len(calls) == 1 and len(client.posts) == before + 1


def test_resume_starts_follow_up_turn(tmp_path, monkeypatch):
    client, post, skills, calls = _setup(tmp_path, monkeypatch, continue_turn=True)
    before = len(client.posts)
    turns = []

    def start_turn(space, thread, text, *, persona_id=None, key):
        turns.append(key)
        return "ran"

    _resume(tmp_path, client, skills, start_turn=start_turn)
    assert turns == ["chat-approval-follow-up-" + post.message_id]
    assert len(client.posts) == before


def test_resume_after_expiry_runs_nothing(tmp_path, monkeypatch):
    client, post, skills, calls = _setup(tmp_path, monkeypatch)
    before = len(client.posts)
    late = NOW + CHAT_APPROVAL_LIFETIME + timedelta(minutes=1)
    _resume(tmp_path, client, skills, now=late)
    assert calls == []
    assert len(client.posts) == before + 1
    expected = LANG.chat_approval_resume_expired_line.replace("{declarations}", "C")
    assert expected in client.posts[-1][0]
    assert "ok A" in client.posts[-1][0]


def test_held_lock_skips_the_question(tmp_path, monkeypatch):
    client, post, skills, calls = _setup(tmp_path, monkeypatch)
    before = len(client.posts)
    with file_lock(ca._lock_path(tmp_path / "state", post.message_id)):
        _resume(tmp_path, client, skills)
    assert calls == [] and len(client.posts) == before


def test_no_record_is_left_alone(tmp_path, monkeypatch):
    client, post, skills, calls = _setup(tmp_path, monkeypatch)
    ca._run_path(tmp_path / "state", post.message_id).unlink()
    before = len(client.posts)
    assert _resume(tmp_path, client, skills) == ()
    assert calls == [] and len(client.posts) == before


def test_interrupted_line_is_not_done(tmp_path, monkeypatch):
    client, post, skills, calls = _setup(
        tmp_path, monkeypatch, detail="DUPLICATE", continue_turn=True
    )
    turns = []
    _resume(tmp_path, client, skills, start_turn=lambda *a, **k: turns.append(1) or "ran")
    expected = LANG.chat_approval_interrupted_line.replace("{declaration}", "C")
    assert expected in client.posts[-1][0]
    assert turns == []


def test_record_round_trip_and_bad_files(tmp_path, monkeypatch, caplog):
    rec = _RunRecord("m1", 1, ((0, "done", "x"),), False)
    _save_run(tmp_path, rec)
    assert _load_run(ca._run_path(tmp_path, "m1"))[0] == rec
    client, post, skills, calls = _setup(tmp_path, monkeypatch)
    path = ca._run_path(tmp_path / "state", post.message_id)
    for bad in ('{"kind": "chat_approval_run", "version": 2}', "{nope"):
        path.write_text(bad)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _resume(tmp_path, client, skills) == ()
        assert path.name in caplog.text
    assert calls == []


def test_resume_after_expiry_delivers_when_every_line_ran(tmp_path, monkeypatch):
    client, post, skills, calls = _setup(tmp_path, monkeypatch)
    real_post_result = ca._post_result

    def stop_before_delivery(*args, **kw):
        raise Stop()

    monkeypatch.setattr(ca, "_post_result", stop_before_delivery)
    with pytest.raises(Stop):
        _resume(tmp_path, client, skills)
    monkeypatch.setattr(ca, "_post_result", real_post_result)
    before = len(client.posts)
    calls.clear()
    late = NOW + CHAT_APPROVAL_LIFETIME + timedelta(minutes=1)
    _resume(tmp_path, client, skills, now=late)
    assert calls == []
    assert len(client.posts) == before + 1
    text = client.posts[-1][0]
    assert all(f"ok {n}" in text for n in NAMES)
    assert LANG.chat_approval_resume_expired_line.split("{declarations}")[0] not in text
