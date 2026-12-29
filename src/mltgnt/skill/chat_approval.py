"""Reaction approval for declarations of a chat reply that need approval."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

from mltgnt.config import file_lock

from mltgnt._atomic_write import atomic_write_text
from mltgnt.ask import (
    Ask,
    AskInputError,
    AskOption,
    AskStore,
    answer_from_reaction,
    post_ask,
)
from mltgnt.config.language import LanguagePack, get_language_pack
from mltgnt.interfaces.media import MediaClient
from mltgnt.skill.declarations import DeclaredLine, DeclarationResult, run_declaration
from mltgnt.skill.models import SkillMeta

__all__ = [
    "CHAT_APPROVAL_LIFETIME",
    "ChatApprovalPost",
    "chat_approval_store",
    "post_approval_ask",
    "chat_approval_reaction_hook",
    "resume_approved_asks",
]

_log = logging.getLogger(__name__)

CHAT_APPROVAL_LIFETIME = timedelta(hours=24)

_KIND = "chat_declaration_approval"
_VERSION = 1


@dataclass(frozen=True)
class ChatApprovalPost:
    ask: Ask | None
    message_id: str | None
    pending: tuple[str, ...]


@dataclass(frozen=True)
class _StoredLine:
    skill: str
    declaration: str
    payload_kind: str
    run: tuple[str, ...]
    payload: Any


@dataclass(frozen=True)
class _StoredApproval:
    context: dict[str, Any]
    lines: tuple[_StoredLine, ...]
    extra: dict[str, Any] | None
    persona: str | None = None


def chat_approval_store(state_dir: Path) -> AskStore:
    return AskStore(state_dir / "chat-approval-asks")


def _post(
    client: MediaClient,
    text: str,
    space: str,
    thread: str | None,
    extra: Mapping[str, Any] | None,
) -> str | None:
    if extra is not None:
        return client.post(text, space, thread, extra=extra)
    return client.post(text, space, thread)


def _dump_payload(
    pending: Sequence[DeclaredLine],
    context: Mapping[str, Any],
    extra: Mapping[str, Any] | None,
    persona_id: str | None = None,
) -> dict:
    payload: dict[str, Any] = {
        "kind": _KIND,
        "version": _VERSION,
        "context": dict(context),
        "lines": [
            {
                "skill": line.skill,
                "declaration": line.declaration.name,
                "payload_kind": line.declaration.payload,
                "run": list(line.declaration.run),
                "payload": line.payload,
            }
            for line in pending
        ],
    }
    if extra is not None:
        payload["extra"] = dict(extra)
    if persona_id is not None:
        payload["persona"] = persona_id
    return payload


def _parse_payload(raw: Any) -> tuple[_StoredApproval | None, str]:
    if not isinstance(raw, dict) or raw.get("kind") != _KIND:
        return None, "payload is not a chat approval"
    if raw.get("version") != _VERSION:
        return None, f"unsupported version {raw.get('version')!r}"
    context = raw.get("context")
    items = raw.get("lines")
    if not isinstance(context, dict) or not isinstance(items, list) or not items:
        return None, "context or lines missing"
    extra = raw.get("extra")
    if extra is not None and not isinstance(extra, dict):
        return None, "extra is not an object"
    persona = raw.get("persona")
    if persona is not None and not isinstance(persona, str):
        return None, "persona is not a string"
    lines: list[_StoredLine] = []
    for item in items:
        if not isinstance(item, dict):
            return None, "line is not an object"
        skill = item.get("skill")
        name = item.get("declaration")
        kind = item.get("payload_kind")
        run = item.get("run")
        if not (
            isinstance(skill, str)
            and isinstance(name, str)
            and isinstance(kind, str)
            and isinstance(run, list)
            and all(isinstance(r, str) for r in run)
        ):
            return None, "line has wrong field types"
        lines.append(_StoredLine(skill, name, kind, tuple(run), item.get("payload")))
    return _StoredApproval(context, tuple(lines), extra, persona), ""


def _idempotency_key(message_id: str, index: int) -> str:
    digest = hashlib.sha256(json.dumps([message_id, index]).encode()).hexdigest()
    return "chat-approval-" + digest


def _action_line(line: DeclaredLine, language: LanguagePack) -> str:
    name = line.declaration.name
    if line.payload is None:
        return language.chat_approval_action_line.replace("{declaration}", name)
    if isinstance(line.payload, str):
        shown = line.payload
    else:
        shown = json.dumps(line.payload, ensure_ascii=False)
    return language.chat_approval_action_payload_line.replace(
        "{declaration}", name
    ).replace("{payload}", shown)


def post_approval_ask(
    client: MediaClient,
    store: AskStore,
    *,
    space: str,
    thread: str | None,
    body: str,
    lines: Sequence[DeclaredLine],
    context: Mapping[str, Any],
    audience: Sequence[str],
    now: datetime,
    expires_at: datetime | None = None,
    language: LanguagePack | None = None,
    extra: Mapping[str, Any] | None = None,
    persona_id: str | None = None,
) -> ChatApprovalPost:
    if language is None:
        language = get_language_pack()
    pending = [ln for ln in lines if ln.declaration.approval and ln.mark == "ok"]
    if not pending:
        raise AskInputError(
            "no declaration line needs approval",
            hint="post the reply as usual; call post_approval_ask only when a line has approval: true",
        )
    if not audience:
        raise AskInputError(
            "audience is empty",
            hint="pass the user ids that may approve, usually the author of the message",
        )
    payload = _dump_payload(pending, context, extra, persona_id)
    try:
        json.dumps(payload)
    except (TypeError, ValueError) as exc:
        raise AskInputError(
            f"context, payload or extra is not JSON-serialisable: {exc}",
            hint="pass JSON values only; the context, payload and extra are stored on disk until the answer",
        ) from exc
    names = tuple(ln.declaration.name for ln in pending)
    if expires_at is None:
        expires_at = now + CHAT_APPROVAL_LIFETIME

    ask: Ask | None = None
    if callable(getattr(client, "react", None)):
        action_lines = [
            rendered for rendered in (_action_line(ln, language) for ln in pending) if rendered != ""
        ]
        text = body.rstrip() + "\n\n" + language.chat_approval_heading
        if action_lines:
            text += "\n" + "\n".join(action_lines)
        ask = post_ask(
            client,
            store,
            space=space,
            thread=thread,
            text=text,
            options=(AskOption("approve", language.chat_approval_approve_label),),
            now=now,
            expires_at=expires_at,
            audience=audience,
            payload=payload,
            language=language,
            extra=extra,
        )
    if ask is not None:
        return ChatApprovalPost(ask=ask, message_id=ask.message_id, pending=names)
    notice = (
        body.rstrip()
        + "\n\n"
        + language.chat_approval_unsupported_line.replace(
            "{declarations}", ", ".join(names)
        )
    )
    message_id = _post(client, notice, space, thread, extra)
    if message_id is None:
        _log.error("could not post the not-run notice for %s", ", ".join(names))
    return ChatApprovalPost(ask=None, message_id=message_id, pending=names)


_RUN_KIND = "chat_approval_run"
_RUN_VERSION = 1


@dataclass(frozen=True)
class _RunRecord:
    message_id: str
    current: int | None = None
    lines: tuple[tuple[int, str, str], ...] = ()
    delivered: bool = False


def _runs_dir(state_dir: Path) -> Path:
    return state_dir / "chat-approval-asks" / "runs"


def _run_stem(runs: Path, message_id: str) -> Path:
    return runs / hashlib.sha256(message_id.encode()).hexdigest()


def _run_path(state_dir: Path, message_id: str) -> Path:
    return _run_stem(_runs_dir(state_dir), message_id).with_suffix(".json")


def _lock_path(state_dir: Path, message_id: str) -> Path:
    return _run_stem(_runs_dir(state_dir), message_id).with_suffix(".lock")


def _save_run(state_dir: Path, record: _RunRecord) -> None:
    path = _run_path(state_dir, record.message_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "kind": _RUN_KIND,
        "version": _RUN_VERSION,
        "message_id": record.message_id,
        "current": record.current,
        "lines": [
            {"index": i, "status": st, "text": tx} for i, st, tx in record.lines
        ],
        "delivered": record.delivered,
    }
    atomic_write_text(path, json.dumps(data, ensure_ascii=False))


def _load_run(path: Path) -> tuple[_RunRecord | None, str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError) as exc:
        return None, f"unreadable: {exc}"
    if not isinstance(raw, dict) or raw.get("kind") != _RUN_KIND:
        return None, "not a chat approval run record"
    if raw.get("version") != _RUN_VERSION:
        return None, f"unsupported version {raw.get('version')!r}"
    message_id = raw.get("message_id")
    current = raw.get("current")
    items = raw.get("lines")
    delivered = raw.get("delivered")
    if (
        not isinstance(message_id, str)
        or not (current is None or (isinstance(current, int) and not isinstance(current, bool)))
        or not isinstance(items, list)
        or not isinstance(delivered, bool)
    ):
        return None, "fields have wrong types"
    lines: list[tuple[int, str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            return None, "line is not an object"
        idx, st, tx = item.get("index"), item.get("status"), item.get("text")
        if (
            not isinstance(idx, int)
            or isinstance(idx, bool)
            or st not in ("done", "failed")
            or not isinstance(tx, str)
        ):
            return None, "line has wrong field types"
        lines.append((idx, st, tx))
    return _RunRecord(message_id, current, tuple(lines), delivered), ""


@dataclass(frozen=True)
class _Deps:
    client: MediaClient
    skills: Mapping[str, SkillMeta]
    jobs_dir: Path
    exec_done_dir: Path
    timeout: float
    lang: LanguagePack
    start_turn: Callable[..., str] | None
    state_dir: Path
    clock: Callable[[], datetime]


def _default_runner(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, name="mltgnt-chat-approval", daemon=False).start()


def _post_result(
    deps: _Deps, ask: Ask, text: str, extra: Mapping[str, Any] | None
) -> None:
    if _post(deps.client, text, ask.space, ask.thread or ask.message_id, extra) is None:
        _log.error(
            "chat approval result post failed for %s; result lost: %s",
            ask.message_id,
            text,
        )


def _drive(ask: Ask, deps: _Deps, *, resume: bool) -> None:
    lock = _lock_path(deps.state_dir, ask.message_id)
    lock.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        try:
            stack.enter_context(file_lock(lock, timeout=0))
        except TimeoutError:
            _log.debug("chat approval %s is running elsewhere", ask.message_id)
            return
        _drive_locked(ask, deps, resume=resume)


def _drive_locked(ask: Ask, deps: _Deps, *, resume: bool) -> None:
    lang = deps.lang
    path = _run_path(deps.state_dir, ask.message_id)
    record, why = _load_run(path)
    if record is None:
        _log.warning("chat approval run record %s not used: %s", path, why)
        return
    if record.delivered:
        return

    def deliver(text: str, extra: Mapping[str, Any] | None) -> None:
        _post_result(deps, ask, text, extra)
        _save_run(deps.state_dir, replace(record, current=None, delivered=True))

    stored, reason = _parse_payload(ask.payload)
    if stored is None:
        _log.warning("chat approval %s unreadable: %s", ask.message_id, reason)
        deliver(lang.chat_approval_unreadable_text, None)
        return
    rebuilt: list[DeclaredLine] = []
    failures: list[str] = []
    for item in stored.lines:
        meta = deps.skills.get(item.skill)
        decl = None
        if meta is not None:
            decl = next(
                (d for d in meta.declarations if d.name == item.declaration), None
            )
        if meta is None or decl is None:
            failures.append(
                lang.chat_approval_missing_line.replace(
                    "{declaration}", item.declaration
                ).replace("{skill}", item.skill)
            )
            continue
        if (
            not decl.approval
            or tuple(decl.run) != item.run
            or decl.payload != item.payload_kind
        ):
            failures.append(
                lang.chat_approval_changed_line.replace("{declaration}", item.declaration)
            )
            continue
        rebuilt.append(
            DeclaredLine(
                skill=item.skill,
                skill_dir=meta.path.parent,
                declaration=decl,
                payload=item.payload,
                raw="",
            )
        )
    if failures:
        deliver("\n".join(failures), stored.extra)
        return

    outcomes: dict[int, tuple[str, str]] = {i: (st, tx) for i, st, tx in record.lines}
    interrupted = record.current

    def snapshot(current: int | None) -> _RunRecord:
        return replace(
            record,
            current=current,
            lines=tuple((i, *outcomes[i]) for i in sorted(outcomes)),
        )

    missing = ", ".join(
        ln.declaration.name for i, ln in enumerate(rebuilt) if i not in outcomes
    )
    if resume and missing and deps.clock() >= ask.expires_at:
        parts = [outcomes[i][1] for i in sorted(outcomes)]
        parts.append(
            lang.chat_approval_resume_expired_line.replace("{declarations}", missing)
        )
        deliver("\n".join(parts), stored.extra)
        return

    shown: list[tuple[str, str]] = []
    for index, line in enumerate(rebuilt):
        name = line.declaration.name
        if index in outcomes:
            continue
        _save_run(deps.state_dir, snapshot(index))
        try:
            result = run_declaration(
                line,
                context=dict(stored.context),
                jobs_dir=deps.jobs_dir,
                exec_done_dir=deps.exec_done_dir,
                timeout=deps.timeout,
                idempotency_key=_idempotency_key(ask.message_id, index),
                approved=True,
            )
        except Exception as exc:
            _log.exception("chat approval run of %s failed for %s", name, ask.message_id)
            result = DeclarationResult(status="failed", detail=str(exc))
        if result.status == "done":
            text = result.text.strip() or lang.chat_approval_done_line.replace(
                "{declaration}", name
            )
            outcomes[index] = ("done", text)
        elif index == interrupted and result.detail == "DUPLICATE":
            outcomes[index] = (
                "failed",
                lang.chat_approval_interrupted_line.replace("{declaration}", name),
            )
        else:
            outcomes[index] = (
                "failed",
                lang.chat_approval_failed_line.replace("{declaration}", name).replace(
                    "{detail}", result.detail or result.status
                ),
            )
        _save_run(deps.state_dir, snapshot(None))

    all_done = all(outcomes[i][0] == "done" for i in range(len(rebuilt)))
    results = [outcomes[i][1] for i in range(len(rebuilt))]
    shown = [
        (ln.declaration.name, outcomes[i][1])
        for i, ln in enumerate(rebuilt)
        if outcomes[i][0] == "done"
    ]
    wants = any(ln.declaration.continue_turn for ln in rebuilt)
    if wants and all_done:
        if deps.start_turn is None:
            _log.warning(
                "continue_turn set on %s but no start_turn connected; posting the result",
                ", ".join(ln.declaration.name for ln in rebuilt),
            )
        else:
            follow_up = lang.chat_approval_follow_up_text.replace(
                "{results}",
                "\n".join(
                    lang.chat_approval_follow_up_line.replace("{declaration}", n).replace(
                        "{result}", r
                    )
                    for n, r in shown
                ),
            )
            try:
                outcome = deps.start_turn(
                    ask.space,
                    ask.thread or ask.message_id,
                    follow_up,
                    persona_id=stored.persona,
                    key="chat-approval-follow-up-" + ask.message_id,
                )
            except Exception:
                _log.exception(
                    "chat approval follow-up turn raised for %s", ask.message_id
                )
                outcome = "failed"
            if outcome in ("ran", "queued"):
                _save_run(deps.state_dir, replace(snapshot(None), delivered=True))
                return
            _log.error(
                "chat approval follow-up turn for %s did not start (%s); posting the result",
                ask.message_id,
                outcome,
            )
    _post_result(deps, ask, "\n".join(results), stored.extra)
    _save_run(deps.state_dir, replace(snapshot(None), delivered=True))


def _make_deps(
    state_dir, client, skills, jobs_dir, exec_done_dir, timeout, clock, language, start_turn
) -> _Deps:
    return _Deps(
        client=client,
        skills=skills,
        jobs_dir=jobs_dir,
        exec_done_dir=exec_done_dir,
        timeout=timeout,
        lang=language or get_language_pack(),
        start_turn=start_turn,
        state_dir=state_dir,
        clock=clock or (lambda: datetime.now(UTC)),
    )


def chat_approval_reaction_hook(
    state_dir: Path,
    client: MediaClient,
    *,
    skills: Mapping[str, SkillMeta],
    jobs_dir: Path,
    exec_done_dir: Path,
    timeout: float = 120.0,
    clock: Callable[[], datetime] | None = None,
    runner: Callable[[Callable[[], None]], None] | None = None,
    language: LanguagePack | None = None,
    start_turn: Callable[..., str] | None = None,
) -> Callable[[Any], None]:
    run_in = runner or _default_runner
    deps = _make_deps(
        state_dir, client, skills, jobs_dir, exec_done_dir, timeout, clock, language, start_turn
    )
    store = chat_approval_store(state_dir)

    def receiver(ask: Ask) -> None:
        payload = ask.payload
        if not isinstance(payload, dict) or payload.get("kind") != _KIND:
            return
        if ask.answer_key != "approve":
            return
        _save_run(state_dir, _RunRecord(ask.message_id))
        run_in(lambda: _drive(ask, deps, resume=False))

    def hook(reaction: Any) -> None:
        answer_from_reaction(
            reaction,
            client=client,
            store=store,
            receivers=(receiver,),
            now=deps.clock(),
            language=language,
        )

    return hook


def resume_approved_asks(
    state_dir: Path,
    client: MediaClient,
    *,
    skills: Mapping[str, SkillMeta],
    jobs_dir: Path,
    exec_done_dir: Path,
    timeout: float = 120.0,
    clock: Callable[[], datetime] | None = None,
    runner: Callable[[Callable[[], None]], None] | None = None,
    language: LanguagePack | None = None,
    start_turn: Callable[..., str] | None = None,
) -> tuple[str, ...]:
    """Go on with approved questions whose run stopped before it was delivered."""
    run_in = runner or _default_runner
    deps = _make_deps(
        state_dir, client, skills, jobs_dir, exec_done_dir, timeout, clock, language, start_turn
    )
    asks = chat_approval_store(state_dir).load(deps.clock())
    handed: list[str] = []
    for ask in asks:
        payload = ask.payload
        if (
            not isinstance(payload, dict)
            or payload.get("kind") != _KIND
            or ask.status != "answered"
            or ask.answer_key != "approve"
        ):
            continue
        path = _run_path(state_dir, ask.message_id)
        if not path.exists():
            continue
        record, why = _load_run(path)
        if record is None:
            _log.warning("chat approval run record %s skipped: %s", path, why)
            continue
        if record.delivered:
            continue
        _log.info("resuming chat approval %s", ask.message_id)
        handed.append(ask.message_id)
        run_in(partial(_drive, ask, deps, resume=True))
    _remove_orphans(state_dir, {a.message_id for a in asks})
    if not handed:
        _log.debug("no chat approval run to resume")
    return tuple(handed)


def _remove_orphans(state_dir: Path, known: set[str]) -> None:
    runs = _runs_dir(state_dir)
    if not runs.is_dir():
        return
    keep = {_run_stem(runs, m).name for m in known}
    for json_path in runs.glob("*.json"):
        if json_path.stem in keep:
            continue
        lock = json_path.with_suffix(".lock")
        try:
            with file_lock(lock, timeout=0):
                json_path.unlink(missing_ok=True)
                lock.unlink(missing_ok=True)
        except TimeoutError:
            continue
        except OSError:
            _log.warning("could not remove chat approval run record %s", json_path)
