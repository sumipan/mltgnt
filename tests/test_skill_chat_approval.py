"""Chat approval of declarations through reaction questions."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mltgnt.ask import AskInputError, expire_asks
from mltgnt.config.language import get_language_pack
from mltgnt.media._core.hooks import HookRegistry
from mltgnt.media._core.types import MediaEvent, MediaReaction
from mltgnt.skill.chat_approval import (
    CHAT_APPROVAL_LIFETIME,
    chat_approval_reaction_hook,
    chat_approval_store,
    post_approval_ask,
)
from mltgnt.skill.declarations import DeclaredLine, DeclarationResult
from mltgnt.skill.models import Declaration, SkillMeta

NOW = datetime(2025, 6, 15, 12, 0, tzinfo=UTC)
LANG = get_language_pack()


@dataclass
class FakeClient:
    react_ok: bool = True
    posts: list = field(default_factory=list)
    reacts: list = field(default_factory=list)
    updates: list = field(default_factory=list)
    extras: list = field(default_factory=list)
    n: int = 0

    def post(self, text, space, thread, *, extra=None):
        self.n += 1
        self.extras.append(extra)
        self.posts.append((text, space, thread))
        return f"{space}:{self.n}"

    def react(self, message_id, name):
        self.reacts.append((message_id, name))
        return self.react_ok

    def update(self, message_id, text):
        self.updates.append((message_id, text))


class NoReactClient:
    def __init__(self):
        self.posts = []
        self.extras = []

    def post(self, text, space, thread, *, extra=None):
        self.extras.append(extra)
        self.posts.append((text, space, thread))
        return "m1"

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


def _lines(tmp_path, names=("SEND_IT",)):
    return [
        DeclaredLine(skill="mail", skill_dir=tmp_path, declaration=_decl(n),
                     payload=f"to {n}", raw="")
        for n in names
    ]


@pytest.fixture
def calls(monkeypatch):
    rec = []

    def fake(line, **kw):
        rec.append((line.declaration.name, line.payload, kw))
        return DeclarationResult(status="done", text="sent")

    monkeypatch.setattr("mltgnt.skill.chat_approval.run_declaration", fake)
    return rec


def _post(client, tmp_path, names=("SEND_IT",), **kw):
    args = dict(
        space="sp", thread="t1", body="Hello\n", lines=_lines(tmp_path, names),
        context={"k": "v"}, audience=["u1"], now=NOW,
    )
    args.update(kw)
    return post_approval_ask(client, chat_approval_store(tmp_path / "state"), **args)


def _hook(tmp_path, client, skills=None, **kw):
    return chat_approval_reaction_hook(
        tmp_path / "state", client,
        skills=skills if skills is not None else _skills(tmp_path),
        jobs_dir=tmp_path / "jobs", exec_done_dir=tmp_path / "done",
        clock=lambda: NOW + timedelta(minutes=1),
        runner=kw.pop("runner", lambda fn: fn()), **kw,
    )


def _status(post, tmp_path=None):
    store = chat_approval_store(tmp_path / "state")
    return store.load(NOW)[0].status


def _react(post, name="white_check_mark", author="u1"):
    return MediaReaction(space_id="sp", message_id=post.message_id, name=name, author=author)


def test_one_declaration_posts_one_question_with_reactions(tmp_path):
    client = FakeClient()
    post = _post(client, tmp_path)
    assert post.ask is not None and post.pending == ("SEND_IT",)
    assert len(client.posts) == 1
    text = client.posts[0][0]
    assert text.startswith("Hello\n\n" + LANG.chat_approval_heading)
    assert "- SEND_IT: to SEND_IT" in text
    assert [r[1] for r in client.reacts] == ["white_check_mark", "x"]
    stored = chat_approval_store(tmp_path / "state")
    assert _status(post, tmp_path) == "open"
    assert post.ask.expires_at == NOW + CHAT_APPROVAL_LIFETIME


def test_two_declarations_one_question_approve_runs_both(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path, names=("SEND_IT", "SEND_TOO"))
    assert len(client.posts) == 1
    _hook(tmp_path, client)(_react(post))
    assert [c[0] for c in calls] == ["SEND_IT", "SEND_TOO"]
    assert calls[0][2]["approved"] is True
    assert calls[0][2]["context"] == {"k": "v"}


def test_approve_runs_once_when_reaction_arrives_twice(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    hook = _hook(tmp_path, client)
    hook(_react(post))
    hook(_react(post))
    assert len(calls) == 1
    assert client.posts[-1] == ("sent", "sp", "t1")
    assert len(client.posts) == 2


def test_cancel_runs_nothing(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    _hook(tmp_path, client)(_react(post, "x"))
    assert calls == [] and len(client.posts) == 1


def test_expired_runs_nothing(tmp_path, calls):
    late = NOW + CHAT_APPROVAL_LIFETIME + timedelta(minutes=1)
    client = FakeClient()
    post = _post(client, tmp_path)
    expire_asks(client=client, store=chat_approval_store(tmp_path / "state"),
                receivers=(), now=late)
    assert client.updates
    _hook(tmp_path, client)(_react(post))
    assert calls == []
    # late reaction without expire_asks having run
    other = tmp_path / "b"
    other.mkdir()
    client2 = FakeClient()
    post2 = _post(client2, other)
    hook = chat_approval_reaction_hook(
        other / "state", client2, skills=_skills(tmp_path),
        jobs_dir=tmp_path, exec_done_dir=tmp_path, clock=lambda: late,
        runner=lambda fn: fn(),
    )
    hook(_react(post2))
    assert calls == []


def test_reaction_outside_audience_runs_nothing(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    _hook(tmp_path, client)(_react(post, author="other"))
    assert calls == []


def test_typed_reply_does_not_answer(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    reg = HookRegistry()
    reg.on_reaction(_hook(tmp_path, client))
    handled = reg.run_on_inbound(MediaEvent(
        space_id="sp", conversation_id="sp:t1", message_id="x", author="u1", text="OK"))
    assert not handled
    assert calls == []
    assert _status(post, tmp_path) == "open"


def test_answer_after_restart_uses_disk_only(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path, names=("SEND_IT", "SEND_TOO"))
    hook = _hook(tmp_path, client, skills=_skills(tmp_path))
    hook(_react(post))
    assert [c[1] for c in calls] == ["to SEND_IT", "to SEND_TOO"]
    assert calls[0][2]["context"] == {"k": "v"}


@pytest.mark.parametrize("case", ["removed", "skill_removed", "run", "approval", "payload"])
def test_missing_or_changed_declaration_fails_without_running(tmp_path, calls, case):
    client = FakeClient()
    post = _post(client, tmp_path, names=("SEND_IT", "SEND_TOO"))
    if case == "removed":
        skills = {}
    elif case == "skill_removed":
        skills = _skills(tmp_path, [_decl()])
    else:
        change = {"run": dict(run=("false",)), "approval": dict(approval=False),
                  "payload": dict(payload="json")}[case]
        skills = _skills(tmp_path, [_decl(), _decl("SEND_TOO", **change)])
    _hook(tmp_path, client, skills=skills)(_react(post))
    assert calls == []
    assert "not run" in client.posts[-1][0]
    assert "SEND_TOO" in client.posts[-1][0]


def test_unreadable_payload_posts_notice(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    path = tmp_path / "state" / "chat-approval-asks" / "asks.json"
    raw = path.read_text()
    assert '"version": 1' in raw
    path.write_text(raw.replace('"version": 1', '"version": 99'))
    _hook(tmp_path, client)(_react(post))
    assert calls == []
    assert client.posts[-1][0] == LANG.chat_approval_unreadable_text


@pytest.mark.parametrize("kind", ["react_fails", "no_react"])
def test_no_reactions_posts_reply_with_not_run_notice(tmp_path, kind):
    client = FakeClient(react_ok=False) if kind == "react_fails" else NoReactClient()
    post = _post(client, tmp_path)
    assert post.ask is None and post.message_id is not None
    text, _space, thread = client.posts[-1]
    assert text.startswith("Hello")
    assert LANG.chat_approval_unsupported_line.replace("{declarations}", "SEND_IT") in text
    assert thread == "t1"
    assert chat_approval_store(tmp_path / "state").load(NOW) == ()


def test_invalid_input_raises(tmp_path):
    client = FakeClient()
    cases = [
        dict(lines=[]),
        dict(audience=[]),
        dict(context={"x": object()}),
    ]
    for kw in cases:
        with pytest.raises(AskInputError) as ei:
            _post(client, tmp_path, **kw)
        assert ei.value.code == "ASK_INPUT_INVALID"
    assert client.posts == []


def test_default_runner_does_not_block_hook(tmp_path, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def slow(line, **kw):
        started.set()
        release.wait(5)
        return DeclarationResult(status="done", text="sent")

    monkeypatch.setattr("mltgnt.skill.chat_approval.run_declaration", slow)
    client = FakeClient()
    post = _post(client, tmp_path)
    hook = chat_approval_reaction_hook(
        tmp_path / "state", client, skills=_skills(tmp_path),
        jobs_dir=tmp_path, exec_done_dir=tmp_path, clock=lambda: NOW,
    )
    hook(_react(post))
    assert started.wait(5)
    assert len(client.posts) == 1
    release.set()
    for t in threading.enumerate():
        if t.name == "mltgnt-chat-approval":
            t.join(5)
    assert client.posts[-1][0] == "sent"


E = {"username": "persona", "icon_emoji": ":cat:"}


def test_extra_reaches_question_and_result(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path, extra=E)
    assert client.extras == [E]
    _hook(tmp_path, client)(_react(post))
    assert client.posts[-1][0] == "sent"
    assert client.extras == [E, E]


def test_extra_reaches_failure_list(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path, extra=E)
    _hook(tmp_path, client, skills={})(_react(post))
    assert "not run" in client.posts[-1][0]
    assert client.extras[-1] == E


def test_extra_reaches_not_run_notice(tmp_path):
    client = NoReactClient()
    _post(client, tmp_path, extra=E)
    assert client.extras == [E]


def test_payload_without_extra_still_runs(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    path = tmp_path / "state" / "chat-approval-asks" / "asks.json"
    assert '"extra"' not in path.read_text()
    _hook(tmp_path, client)(_react(post))
    assert [c[1] for c in calls] == ["to SEND_IT"]
    assert client.extras == [None, None]


def test_unserialisable_extra_raises_and_posts_nothing(tmp_path):
    client = FakeClient()
    with pytest.raises(AskInputError):
        _post(client, tmp_path, extra={"x": object()})
    assert client.posts == []


def test_extra_not_an_object_is_unreadable(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path, extra=E)
    path = tmp_path / "state" / "chat-approval-asks" / "asks.json"
    raw = path.read_text()
    assert '"extra": {' in raw
    path.write_text(_break_extra(raw))
    _hook(tmp_path, client)(_react(post))
    assert calls == []
    assert client.posts[-1][0] == LANG.chat_approval_unreadable_text


def _break_extra(raw):
    import json
    data = json.loads(raw)

    def walk(o):
        if isinstance(o, dict):
            if o.get("kind") == "chat_declaration_approval":
                o["extra"] = "oops"
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(data)
    return json.dumps(data)


# continue_turn: follow-up turn after approval


class FakeStart:
    def __init__(self, outcome="ran", raises=False):
        self.outcome = outcome
        self.raises = raises
        self.calls = []

    def __call__(self, space, thread, text, *, persona_id=None, key):
        self.calls.append((space, thread, text, persona_id, key))
        if self.raises:
            raise RuntimeError("boom")
        return self.outcome


def _cont_skills(tmp_path):
    return _skills(tmp_path, [_decl(continue_turn=True)])


def test_continue_turn_starts_turn_and_posts_no_result(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path, persona_id="guide")
    start = FakeStart()
    _hook(tmp_path, client, skills=_cont_skills(tmp_path), start_turn=start)(_react(post))
    assert len(calls) == 1
    assert len(start.calls) == 1
    space, thread, text, persona, key = start.calls[0]
    assert (space, thread, persona) == ("sp", "t1", "guide")
    marker = LANG.chat_approval_follow_up_text.split("{results}")[0]
    assert text.startswith(marker)
    assert "SEND_IT" in text and "sent" in text
    assert key.startswith("chat-approval-follow-up-")
    assert len(client.posts) == 1


def test_no_continue_turn_posts_result(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    start = FakeStart()
    _hook(tmp_path, client, start_turn=start)(_react(post))
    assert start.calls == []
    assert client.posts[-1] == ("sent", "sp", "t1")


def test_continue_turn_not_called_when_a_line_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "mltgnt.skill.chat_approval.run_declaration",
        lambda line, **kw: DeclarationResult(status="failed", detail="bad"),
    )
    client = FakeClient()
    post = _post(client, tmp_path)
    start = FakeStart()
    _hook(tmp_path, client, skills=_cont_skills(tmp_path), start_turn=start)(_react(post))
    assert start.calls == []
    expected = LANG.chat_approval_failed_line.replace("{declaration}", "SEND_IT").replace("{detail}", "bad")
    assert client.posts[-1][0] == expected


@pytest.mark.parametrize("name", ["x", "hourglass"])
def test_continue_turn_not_called_on_cancel(tmp_path, calls, name):
    client = FakeClient()
    post = _post(client, tmp_path)
    start = FakeStart()
    _hook(tmp_path, client, skills=_cont_skills(tmp_path), start_turn=start)(_react(post, name=name))
    assert start.calls == [] and calls == []
    assert len(client.posts) == 1


def test_continue_turn_not_called_on_expiry(tmp_path, calls):
    late = NOW + CHAT_APPROVAL_LIFETIME + timedelta(minutes=1)
    client = FakeClient()
    post = _post(client, tmp_path)
    expire_asks(client=client, store=chat_approval_store(tmp_path / "state"),
                receivers=(), now=late)
    start = FakeStart()
    hook = chat_approval_reaction_hook(
        tmp_path / "state", client, skills=_cont_skills(tmp_path),
        jobs_dir=tmp_path / "jobs", exec_done_dir=tmp_path / "done",
        clock=lambda: late, runner=lambda fn: fn(), start_turn=start,
    )
    hook(_react(post))
    assert start.calls == [] and calls == []
    assert len(client.posts) == 1


def test_continue_turn_not_called_on_late_reaction(tmp_path, calls):
    late = NOW + CHAT_APPROVAL_LIFETIME + timedelta(minutes=1)
    client = FakeClient()
    post = _post(client, tmp_path)
    start = FakeStart()
    hook = chat_approval_reaction_hook(
        tmp_path / "state", client, skills=_cont_skills(tmp_path),
        jobs_dir=tmp_path / "jobs", exec_done_dir=tmp_path / "done",
        clock=lambda: late, runner=lambda fn: fn(), start_turn=start,
    )
    hook(_react(post))
    assert start.calls == [] and calls == []
    assert len(client.posts) == 1


def test_continue_turn_once_for_double_reaction(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    start = FakeStart()
    hook = _hook(tmp_path, client, skills=_cont_skills(tmp_path), start_turn=start)
    hook(_react(post))
    hook(_react(post))
    assert len(start.calls) == 1


@pytest.mark.parametrize("case", ["none", "failed", "raises"])
def test_continue_turn_falls_back_to_result_post(tmp_path, calls, case):
    client = FakeClient()
    post = _post(client, tmp_path)
    start = {
        "none": None,
        "failed": FakeStart("failed"),
        "raises": FakeStart(raises=True),
    }[case]
    _hook(tmp_path, client, skills=_cont_skills(tmp_path), start_turn=start)(_react(post))
    assert client.posts[-1] == ("sent", "sp", "t1")


def test_queued_start_posts_no_result(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    _hook(tmp_path, client, skills=_cont_skills(tmp_path), start_turn=FakeStart("queued"))(_react(post))
    assert len(client.posts) == 1


def test_payload_without_persona_still_runs(tmp_path, calls):
    client = FakeClient()
    post = _post(client, tmp_path)
    start = FakeStart()
    _hook(tmp_path, client, skills=_cont_skills(tmp_path), start_turn=start)(_react(post))
    assert start.calls[0][3] is None


def test_persona_not_a_string_is_unreadable(tmp_path, calls):
    import json
    client = FakeClient()
    post = _post(client, tmp_path, persona_id="guide")
    path = tmp_path / "state" / "chat-approval-asks" / "asks.json"
    raw = path.read_text()
    assert '"persona": "guide"' in raw
    path.write_text(raw.replace('"persona": "guide"', '"persona": 5'))
    json.loads(path.read_text())
    _hook(tmp_path, client)(_react(post))
    assert calls == []
    assert client.posts[-1][0] == LANG.chat_approval_unreadable_text


def _pack(**kw):
    import dataclasses

    return dataclasses.replace(get_language_pack(), **kw)


def _mixed_lines(tmp_path):
    return [
        DeclaredLine(skill="mail", skill_dir=tmp_path, declaration=_decl("SEND_IT"),
                     payload="x", raw=""),
        DeclaredLine(skill="mail", skill_dir=tmp_path, declaration=_decl("SEND_TOO"),
                     payload=None, raw=""),
    ]


def test_empty_templates_leave_no_hole_after_heading(tmp_path):
    client = FakeClient()
    pack = _pack(chat_approval_action_line="", chat_approval_action_payload_line="")
    _post(client, tmp_path, lines=_mixed_lines(tmp_path), language=pack)
    text = client.posts[0][0]
    head = "Hello\n\n" + pack.chat_approval_heading
    assert text.startswith(head + "\n\n")
    assert not text.startswith(head + "\n\n\n")


def test_empty_payload_template_keeps_plain_line_adjacent(tmp_path):
    client = FakeClient()
    pack = _pack(chat_approval_action_payload_line="")
    _post(client, tmp_path, lines=_mixed_lines(tmp_path), language=pack)
    expected = pack.chat_approval_action_line.replace("{declaration}", "SEND_TOO")
    assert client.posts[0][0].startswith(
        "Hello\n\n" + pack.chat_approval_heading + "\n" + expected + "\n\n"
    )


def test_default_pack_question_text_is_exact(tmp_path):
    client = FakeClient()
    _post(client, tmp_path, names=("SEND_IT", "SEND_TOO"))
    assert client.posts[0][0].startswith(
        "Hello\n\n" + LANG.chat_approval_heading
        + "\n- SEND_IT: to SEND_IT\n- SEND_TOO: to SEND_TOO\n\n"
    )


def test_empty_templates_still_run_every_declaration(tmp_path, calls):
    client = FakeClient()
    pack = _pack(chat_approval_action_line="", chat_approval_action_payload_line="")
    post = _post(client, tmp_path, names=("SEND_IT", "SEND_TOO"), language=pack)
    assert post.pending == ("SEND_IT", "SEND_TOO")
    _hook(tmp_path, client)(_react(post))
    assert [c[0] for c in calls] == ["SEND_IT", "SEND_TOO"]
