"""Inbox drain, reply acknowledgement and malformed state files in patrol state."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from mltgnt.config.language import get_language_pack, is_approval, is_cancel_request
from mltgnt.patrol.replies import PatrolReply, append_reply
from mltgnt.patrol.rules import PatrolApproval, PostTargetSnapshot, QuietConfig
from mltgnt.patrol.state import (
    PatrolStateError,
    ack_inbox_replies,
    ack_reply_result,
    load_approvals,
    load_state,
    record_approval,
    record_post,
)

NOW = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
JOB = "job"
SPACE = "space-a"
THREAD = "thread-1"
ID_A = "AB2C"
ID_B = "XY7Z"
NEUTRAL = "hello there"


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "state", tmp_path / "inbox"


def _approve_word() -> str:
    return sorted(get_language_pack().approval_words)[0]


def _cancel_word() -> str:
    return sorted(get_language_pack().cancel_words)[0]


def _job_dir(state_dir: Path) -> Path:
    return state_dir / "patrol" / JOB


def _post(
    state_dir: Path,
    *,
    space: str = SPACE,
    post_id: str = "p1",
    thread_id: str = THREAD,
    targets: tuple[str, ...] = ("t1",),
    posted_at: datetime = NOW,
) -> None:
    record_post(
        state_dir,
        JOB,
        space=space,
        post_id=post_id,
        thread_id=thread_id,
        posted_at=posted_at,
        targets=tuple(PostTargetSnapshot(id=t, signature="s") for t in targets),
        urgent_only=False,
        config=QuietConfig.defaults(),
        now=NOW,
    )


def _approval(
    approval_id: str,
    *,
    status: str = "pending",
    expires_at: datetime = NOW + timedelta(hours=1),
    thread_id: str = THREAD,
    space: str = SPACE,
) -> PatrolApproval:
    return PatrolApproval(
        approval_id=approval_id,
        post_id="p1",
        thread_id=thread_id,
        space=space,
        skill="skill",
        declaration="decl",
        payload=None,
        targets=(PostTargetSnapshot(id="t1", signature="s"),),
        created_at=NOW - timedelta(minutes=5),
        expires_at=expires_at,
        status=status,
    )


def _reply(inbox: Path, text: str, *, at: datetime = NOW, thread: str = THREAD) -> None:
    append_reply(inbox, PatrolReply(space=SPACE, thread=thread, text=text, at=at))


def _statuses(state_dir: Path) -> dict[str, str]:
    return {a.approval_id: a.status for a in load_approvals(state_dir, JOB, NOW)}


def _acked(state_dir: Path) -> set[str]:
    return {a.target_id for a in load_state(state_dir, JOB, NOW).acks.acks}


# --- read position ---------------------------------------------------------


def test_second_call_does_not_return_same_reply(dirs):
    state, inbox = dirs
    _post(state)
    _reply(inbox, NEUTRAL)
    first = ack_inbox_replies(state, JOB, inbox, NOW)
    assert [r.target_ids for r in first] == [frozenset({"t1"})]
    assert ack_inbox_replies(state, JOB, inbox, NOW) == ()


def test_partial_line_is_read_after_completion(dirs):
    state, inbox = dirs
    _post(state)
    inbox.mkdir()
    day_file = inbox / "2026-03-10.jsonl"
    row = json.dumps(
        {"space": SPACE, "thread": THREAD, "text": NEUTRAL, "at": NOW.isoformat()}
    )
    day_file.write_text(row, encoding="utf-8")
    assert ack_inbox_replies(state, JOB, inbox, NOW) == ()
    assert _acked(state) == set()
    day_file.write_text(row + "\n", encoding="utf-8")
    results = ack_inbox_replies(state, JOB, inbox, NOW)
    assert [r.target_ids for r in results] == [frozenset({"t1"})]


def test_missing_inbox_dir_returns_empty(dirs):
    state, inbox = dirs
    assert ack_inbox_replies(state, JOB, inbox, NOW) == ()


@pytest.mark.parametrize("content", ["[1, 2]", '"text"', '{"2026-03-10.jsonl": "x"}'])
def test_malformed_offsets_are_treated_as_empty(dirs, content):
    state, inbox = dirs
    _post(state)
    _reply(inbox, NEUTRAL)
    _job_dir(state).mkdir(parents=True, exist_ok=True)
    (_job_dir(state) / "inbox-offsets.json").write_text(content, encoding="utf-8")
    results = ack_inbox_replies(state, JOB, inbox, NOW)
    assert [r.target_ids for r in results] == [frozenset({"t1"})]


# --- same day --------------------------------------------------------------


def test_same_day_reply_acks_targets_of_thread_post(dirs):
    state, inbox = dirs
    _post(state, targets=("t1", "t2"))
    _post(state, post_id="p2", thread_id="other", targets=("t3",))
    _reply(inbox, NEUTRAL)
    results = ack_inbox_replies(state, JOB, inbox, NOW)
    assert [r.target_ids for r in results] == [frozenset({"t1", "t2"})]
    assert _acked(state) == {"t1", "t2"}


def test_previous_day_reply_is_consumed_without_ack(dirs):
    state, inbox = dirs
    _post(state)
    _reply(inbox, NEUTRAL, at=NOW - timedelta(days=1))
    assert ack_inbox_replies(state, JOB, inbox, NOW) == ()
    assert _acked(state) == set()
    # Offset moved: a later call does not re-read the old row either.
    assert ack_inbox_replies(state, JOB, inbox, NOW) == ()
    assert (_job_dir(state) / "inbox-offsets.json").is_file()


# --- approval answers ------------------------------------------------------


def test_approve_word_approves_pending(dirs):
    state, inbox = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    assert is_approval(_approve_word())
    _reply(inbox, _approve_word())
    (result,) = ack_inbox_replies(state, JOB, inbox, NOW)
    assert result.approval_id == ID_A
    assert _statuses(state) == {ID_A: "approved"}


def test_cancel_word_rejects_pending(dirs):
    state, inbox = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    assert is_cancel_request(_cancel_word())
    _reply(inbox, _cancel_word())
    (result,) = ack_inbox_replies(state, JOB, inbox, NOW)
    assert result.approval_id == ID_A
    assert _statuses(state) == {ID_A: "rejected"}


def test_neutral_text_keeps_pending_but_acks_targets(dirs):
    state, inbox = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    assert not is_approval(NEUTRAL) and not is_cancel_request(NEUTRAL)
    _reply(inbox, NEUTRAL)
    (result,) = ack_inbox_replies(state, JOB, inbox, NOW)
    assert result.approval_id is None
    assert result.target_ids == frozenset({"t1"})
    assert _statuses(state) == {ID_A: "pending"}
    assert _acked(state) == {"t1"}


# --- choosing the approval -------------------------------------------------


def _two_open(state: Path) -> None:
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    record_approval(state, JOB, _approval(ID_B), NOW)


def test_named_id_selects_that_approval(dirs):
    state, inbox = dirs
    _two_open(state)
    _reply(inbox, f"{ID_B} {_approve_word()}")
    (result,) = ack_inbox_replies(state, JOB, inbox, NOW)
    assert result.approval_id == ID_B
    assert _statuses(state) == {ID_A: "pending", ID_B: "approved"}


@pytest.mark.parametrize("names", [(), (ID_A, ID_B)])
def test_no_id_or_both_ids_select_none(dirs, names):
    state, inbox = dirs
    _two_open(state)
    _reply(inbox, " ".join((*names, _approve_word())))
    (result,) = ack_inbox_replies(state, JOB, inbox, NOW)
    assert result.approval_id is None
    assert _statuses(state) == {ID_A: "pending", ID_B: "pending"}


@pytest.mark.parametrize("kind", ["expired", "answered"])
def test_naming_closed_approval_selects_none(dirs, kind):
    state, inbox = dirs
    _post(state)
    if kind == "expired":
        closed = _approval(ID_A, expires_at=NOW - timedelta(minutes=1))
    else:
        closed = _approval(ID_A, status="approved")
    record_approval(state, JOB, closed, NOW)
    record_approval(state, JOB, _approval(ID_B), NOW)
    _reply(inbox, f"{ID_A} {_cancel_word()}")
    (result,) = ack_inbox_replies(state, JOB, inbox, NOW)
    assert result.approval_id is None
    assert _statuses(state) == {ID_A: closed.status, ID_B: "pending"}


def test_single_open_approval_in_thread_is_chosen_without_id(dirs):
    state, inbox = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    record_approval(state, JOB, _approval(ID_B, thread_id="other"), NOW)
    _reply(inbox, _approve_word())
    (result,) = ack_inbox_replies(state, JOB, inbox, NOW)
    assert result.approval_id == ID_A
    assert _statuses(state) == {ID_A: "approved", ID_B: "pending"}


# --- bad inbox input -------------------------------------------------------


def test_bad_rows_are_skipped_and_valid_row_is_processed(dirs):
    state, inbox = dirs
    _post(state)
    inbox.mkdir()
    good = {"space": SPACE, "thread": THREAD, "text": NEUTRAL, "at": NOW.isoformat()}
    naive = dict(good, at="2026-03-10T12:00:00")
    missing = {"space": SPACE, "thread": THREAD, "at": NOW.isoformat()}
    lines = ["{not json", json.dumps(missing), json.dumps(naive), json.dumps(good)]
    (inbox / "2026-03-10.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    results = ack_inbox_replies(state, JOB, inbox, NOW)
    assert [r.target_ids for r in results] == [frozenset({"t1"})]


# --- thread=None -----------------------------------------------------------


def test_thread_none_acks_latest_post_in_space_only(dirs):
    state, _ = dirs
    _post(state, post_id="p1", thread_id="th1", targets=("t1",))
    _post(state, post_id="p2", thread_id="th2", targets=("t2",))
    _post(state, space="space-b", post_id="p3", thread_id="th3", targets=("t3",))
    result = ack_reply_result(state, JOB, SPACE, None, NOW)
    assert result.target_ids == frozenset({"t2"})
    assert _acked(state) == {"t2"}


def test_thread_none_uses_post_thread_for_approval(dirs):
    state, _ = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    result = ack_reply_result(state, JOB, SPACE, None, NOW, text=_approve_word())
    assert result.approval_id == ID_A


def test_thread_none_without_posts_acks_nothing(dirs):
    state, _ = dirs
    result = ack_reply_result(state, JOB, SPACE, None, NOW)
    assert result.target_ids == frozenset()
    assert _acked(state) == set()


# --- malformed state files -------------------------------------------------

_TS = NOW.isoformat()
_POST = {"space": SPACE, "post_id": "p", "posted_at": _TS, "ack_until": _TS, "targets": []}
_ACK = {"target_id": "t1", "until": _TS}
_APPR = {
    "approval_id": ID_A, "post_id": "p", "space": SPACE, "skill": "s",
    "declaration": "d", "targets": [], "created_at": _TS, "expires_at": _TS,
    "status": "pending",
}


def _bad(base: dict, **over) -> dict:
    return {**base, **over}


POSTS_CASES = [
    "{broken",
    "[]",
    json.dumps({"other": []}),
    json.dumps({"posts": {}}),
    json.dumps({"posts": ["x"]}),
    json.dumps({"posts": [{k: v for k, v in _POST.items() if k != "posted_at"}]}),
    json.dumps({"posts": [_bad(_POST, ack_until="not a date")]}),
    json.dumps({"posts": [_bad(_POST, posted_at="2026-03-10T12:00:00")]}),
    json.dumps({"posts": [_bad(_POST, targets="x")]}),
    json.dumps({"posts": [_bad(_POST, targets=["x"])]}),
    json.dumps({"posts": [_bad(_POST, targets=[{"id": 1, "signature": "s"}])]}),
    json.dumps({"posts": [_bad(_POST, thread_id=5)]}),
]
ACKS_CASES = [
    "{broken",
    "[]",
    json.dumps({"other": []}),
    json.dumps({"acks": "x"}),
    json.dumps({"acks": [1]}),
    json.dumps({"acks": [{"target_id": "t1"}]}),
    json.dumps({"acks": [_bad(_ACK, until="2026-03-10T12:00:00")]}),
    json.dumps({"acks": [_bad(_ACK, target_id=3)]}),
]
APPROVALS_CASES = [
    "{broken",
    "[]",
    json.dumps({"other": []}),
    json.dumps({"approvals": "x"}),
    json.dumps({"approvals": [1]}),
    json.dumps({"approvals": [{k: v for k, v in _APPR.items() if k != "created_at"}]}),
    json.dumps({"approvals": [_bad(_APPR, expires_at="2026-03-10T12:00:00")]}),
    json.dumps({"approvals": [_bad(_APPR, status=1)]}),
    json.dumps({"approvals": [_bad(_APPR, approval_id=None)]}),
    json.dumps({"approvals": [_bad(_APPR, skill=None)]}),
    json.dumps({"approvals": [_bad(_APPR, targets="x")]}),
    json.dumps({"approvals": [_bad(_APPR, targets=[1])]}),
    json.dumps({"approvals": [_bad(_APPR, targets=[{"id": "a"}])]}),
]


def _write(state: Path, name: str, content: str) -> Path:
    _job_dir(state).mkdir(parents=True, exist_ok=True)
    path = _job_dir(state) / name
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize("content", POSTS_CASES)
def test_malformed_posts_raise_with_path(dirs, content):
    state, _ = dirs
    path = _write(state, "posts.json", content)
    with pytest.raises(PatrolStateError) as exc:
        load_state(state, JOB, NOW)
    assert str(path) in str(exc.value)


@pytest.mark.parametrize("content", ACKS_CASES)
def test_malformed_acks_raise_with_path(dirs, content):
    state, _ = dirs
    path = _write(state, "acks.json", content)
    with pytest.raises(PatrolStateError) as exc:
        load_state(state, JOB, NOW)
    assert str(path) in str(exc.value)


@pytest.mark.parametrize("content", APPROVALS_CASES)
def test_malformed_approvals_raise_with_path(dirs, content):
    state, _ = dirs
    path = _write(state, "approvals.json", content)
    with pytest.raises(PatrolStateError) as exc:
        load_approvals(state, JOB, NOW)
    assert str(path) in str(exc.value)


# --- approval rule ---------------------------------------------------------


@pytest.mark.parametrize("text", ["OK", "ok!", "yes 👍", "OK, approve"])
def test_is_approval_accepts_approval_words_only(text):
    assert is_approval(text)


@pytest.mark.parametrize(
    "text",
    ["not ok", "I do not approve this", "is this ok?", "ok?", "ok \uff1f", "hello", "ok cancel"],
)
def test_is_approval_rejects_refusals_and_questions(text):
    assert not is_approval(text)


def test_custom_pack_words_approve_only_alone():
    import dataclasses

    base = get_language_pack()
    word = "\u627f\u8a8d"
    pack = dataclasses.replace(
        base, approval_words=frozenset({word, "go"}), cancel_words=frozenset({"stop"})
    )
    assert is_approval(word, pack)
    assert is_approval(f"go {word}", pack)
    assert not is_approval(f"{word}?", pack)
    assert not is_approval(f"{word}\u3057\u306a\u3044", pack)
    assert not is_approval("ok", pack)


@pytest.mark.parametrize("text", ["not ok", "I do not approve this", "is this ok?"])
def test_refusal_or_question_leaves_approval_pending(dirs, text):
    state, inbox = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    result = ack_reply_result(state, JOB, SPACE, THREAD, NOW, text=text)
    assert result.approval_id is None
    assert _statuses(state) == {ID_A: "pending"}


@pytest.mark.parametrize("fmt", ["OK", "OK {id}", "{id} OK", "ok {id}!"])
def test_ok_forms_approve(dirs, fmt):
    state, _ = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    ack_reply_result(state, JOB, SPACE, THREAD, NOW, text=fmt.format(id=ID_A))
    assert _statuses(state) == {ID_A: "approved"}


def test_cancel_reply_still_rejects(dirs):
    state, _ = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    ack_reply_result(state, JOB, SPACE, THREAD, NOW, text=f"cancel {ID_A}")
    assert _statuses(state) == {ID_A: "rejected"}


def test_new_approval_id_avoids_approval_and_cancel_words(dirs, monkeypatch):
    import dataclasses

    from mltgnt.config import language
    from mltgnt.patrol import state as state_mod

    state, _ = dirs
    monkeypatch.setattr(state_mod, "_APPROVAL_ID_ALPHABET", "AB")
    monkeypatch.setattr(state_mod, "_APPROVAL_ID_LENGTH", 2)
    pack = dataclasses.replace(
        get_language_pack(),
        approval_words=frozenset({"AA", "BB"}),
        cancel_words=frozenset({"AB"}),
    )
    monkeypatch.setattr(language, "_current", pack)
    assert {state_mod.new_approval_id(state, JOB, NOW) for _ in range(20)} == {"BA"}


# --- offsets after a raising reply -----------------------------------------


def test_raising_reply_is_retried_and_earlier_ones_not_reapplied(dirs, monkeypatch, caplog):
    from mltgnt.patrol import state as state_mod

    state, inbox = dirs
    _post(state)
    _reply(inbox, "first")
    _reply(inbox, "boom")
    _reply(inbox, "third")
    real = state_mod._ack_reply
    calls: list[str] = []

    def flaky(*args, text, **kw):
        calls.append(text)
        if text == "boom":
            raise RuntimeError("disk")
        return real(*args, text=text, **kw)

    monkeypatch.setattr(state_mod, "_ack_reply", flaky)
    with caplog.at_level("WARNING"):
        first = ack_inbox_replies(state, JOB, inbox, NOW)
    assert len(first) == 1 and calls == ["first", "boom"]
    assert any("2026-03-10.jsonl" in r.getMessage() for r in caplog.records)

    monkeypatch.setattr(state_mod, "_ack_reply", real)
    calls.clear()
    second = ack_inbox_replies(state, JOB, inbox, NOW)
    assert len(second) == 2  # boom and third, not first again
    assert ack_inbox_replies(state, JOB, inbox, NOW) == ()


def test_replayed_reply_cannot_approve_later_proposal(dirs):
    state, _ = dirs
    _post(state)
    record_approval(state, JOB, _approval(ID_A), NOW)
    ack_reply_result(state, JOB, SPACE, THREAD, NOW, text="OK")
    later = _approval(ID_B)
    later = PatrolApproval(**{**later.__dict__, "post_id": "p2", "created_at": NOW})
    record_approval(state, JOB, later, NOW)
    from mltgnt.patrol.state import _ack_reply

    _ack_reply(
        state, JOB, SPACE, THREAD, NOW, text="OK", replied_at=NOW - timedelta(minutes=1)
    )
    assert _statuses(state)[ID_B] == "pending"
