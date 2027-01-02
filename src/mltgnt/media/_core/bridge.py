"""Media-agnostic flow of one turn: MediaEvent -> admit -> TurnHandler -> post -> finalize.

A reply is posted to the event's thread right away. A delegated task is saved as a
pending record (``state`` / ``space`` / ``thread`` / ``conversation_id`` /
``message_ids`` / ``persona_id`` / optional ``post_options``) and the conversation stays running until the
whoever detects job completion calls ``deliver_result``. Messages queued meanwhile run as the next turn.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from mltgnt._source_markers import strip_leading_source_marker
from mltgnt._turn_display import display_listener
from mltgnt.conversation import session_store, thread_queue
from mltgnt.interfaces.media import MediaClient, Status
from mltgnt.interfaces.turn import HistoryMessage, TurnHandler, TurnInput, TurnResult
from mltgnt.interfaces import id_map
from mltgnt.media._core import thread_reactions
from mltgnt.media._core.config import MediaConfig
from mltgnt.media._core.hooks import HookRegistry
from mltgnt.media._core.pending import PendingStore
from mltgnt.media._core.types import MediaEvent, MediaReaction

__all__ = ["MediaBridge"]

_log = logging.getLogger(__name__)

# Created once per process; tells this process's in-flight records from those of an
# earlier process that had the same pid (for example after a container restart).
_PROCESS_TOKEN = uuid4().hex


class MediaBridge:
    """Run turns for ``handler`` on ``client``; ``deliver_result`` is the completion deliver target."""

    def __init__(
        self,
        client: MediaClient,
        handler: TurnHandler,
        config: MediaConfig,
        hooks: HookRegistry | None = None,
        *,
        pending_prefix: str = "pending-",
    ) -> None:
        self._client = client
        self._handler = handler
        self._config = config
        self._hooks = hooks if hooks is not None else HookRegistry()
        self._pending = PendingStore.from_config(config, prefix=pending_prefix)
        self._recovery_thread = threading.Thread(
            target=self._recover_in_flight, name="media-bridge-recovery", daemon=True
        )
        self._recovery_thread.start()

    def handle_event(self, event: MediaEvent, *, auto_reply: bool = True) -> TurnResult | None:
        """Result of this event's turn; None when stopped by a hook (also when an ``on_inbound`` hook raised), queued, rejected or failed.

        With ``auto_reply=False`` only the ``on_inbound`` hooks run; no turn is started.
        """
        if self._hooks.run_on_inbound(event):
            return None
        if not auto_reply:
            return None
        admission = thread_reactions.admit(
            event.conversation_id,
            event.text,
            client=self._client,
            message_id=event.message_id,
            author=event.author,
            attachments=event.attachments,
        )
        if not admission.proceed:
            return None
        try:
            turn: TurnInput | None = TurnInput(
                conversation_id=event.conversation_id,
                text=event.text,
                attachments=event.attachments,
                history=self._history(event.conversation_id),
                author_id=event.author or None,
            )
        except Exception:
            _log.exception("[bridge] building the turn failed conversation_id=%s", event.conversation_id)
            self._mark_failed((event.message_id,))
            turn = None
        result = None if turn is None else self._run_turn(event.space_id, turn, (event.message_id,))
        if result is None or result.kind != "task" or not result.task_ref:
            self.release(event.space_id, event.conversation_id)
        return result

    def start_turn(
        self,
        space: str,
        thread: str,
        text: str,
        *,
        persona_id: str | None = None,
        key: str,
    ) -> Literal["ran", "queued", "failed"]:
        """Start one turn in a thread without an inbound message.

        ``"ran"``: the turn ran now. ``"queued"``: a turn is in progress, the text
        runs with the next drained turn (which has no ``persona_id``). ``"failed"``:
        the inbox is full or the handler raised. ``key`` is a unique string; a second
        admission of the same key while queued is dropped.
        """
        conversation_id = id_map.to_conversation_id(space, thread)
        admission = thread_queue.admit(conversation_id, text, message_ts=key, author="")
        if admission.status == "queued":
            return "queued"
        if admission.status != "accepted":
            _log.error(
                "[bridge] start_turn rejected conversation_id=%s status=%s",
                conversation_id,
                admission.status,
            )
            return "failed"
        try:
            turn: TurnInput | None = TurnInput(
                conversation_id=conversation_id,
                text=text,
                history=self._history(conversation_id),
                persona_id=persona_id,
                author_id=None,
            )
        except Exception:
            _log.exception("[bridge] building the turn failed conversation_id=%s", conversation_id)
            turn = None
        result = None if turn is None else self._run_turn(space, turn, ())
        if result is None or result.kind != "task" or not result.task_ref:
            self.release(space, conversation_id)
        return "failed" if result is None else "ran"

    def handle_reaction(self, reaction: MediaReaction) -> None:
        """Forward a user reaction to hooks; no turn and no outbound media writes."""
        if reaction.from_bot:
            return
        self._hooks.run_on_reaction(reaction)

    def deliver_result(self, uid: str, body: str, *, post_options: dict[str, Any] | None = None) -> str | None:
        """Post a delegated job's ``body`` to its thread and fire ``on_result``.

        Returns the posted message id; None when ``uid`` is unknown (already
        delivered) or the post failed (the pending record is kept for a retry).
        """
        return self._deliver(uid, body, post_options=post_options, plain_retry=False)

    def _deliver(
        self,
        uid: str,
        body: str,
        *,
        post_options: dict[str, Any] | None = None,
        plain_retry: bool = True,
    ) -> str | None:
        pending = self._pending.consume(uid)
        if pending is None:
            return None
        space = str(pending.get("space") or "")
        thread = pending.get("thread") or None
        conversation_id = str(pending.get("conversation_id") or "")
        message_ids = [str(m) for m in pending.get("message_ids") or [] if m]
        extra = post_options if post_options is not None else pending.get("post_options")
        posted_body = strip_leading_source_marker(body)
        try:
            if plain_retry:
                posted = self._post_recovery(posted_body, space, thread, extra)
            else:
                posted = self._post(posted_body, space, thread, extra)
        except ValueError:
            _log.error("[bridge] result post rejected uid=%s", uid)
            self._save_back(uid, pending)
            return None
        except Exception:
            _log.exception("[bridge] result post raised uid=%s", uid)
            self._save_back(uid, pending)
            return None
        if not posted:
            _log.error("[bridge] result post failed uid=%s", uid)
            self._save_back(uid, pending)
            return None
        try:
            self._set_status(message_ids, Status.DONE)
        except Exception:
            _log.exception("[bridge] marking messages done failed uid=%s", uid)
        try:
            session_store.append_turn(conversation_id, "assistant", posted_body, pending.get("persona_id"))
        except Exception:
            _log.exception("[bridge] storing the assistant turn failed uid=%s", uid)
        try:
            self._hooks.run_on_result(uid, posted_body)
        except Exception:
            _log.exception("[bridge] on_result hooks failed uid=%s", uid)
        self.release(space, conversation_id)
        return posted

    def _save_back(self, uid: str, pending: dict[str, Any]) -> None:
        """Put a consumed pending record back so the result can be delivered again."""
        try:
            self._pending.save(uid, pending)
        except Exception:
            _log.exception("[bridge] saving the pending record back failed uid=%s", uid)

    def _mark_failed(self, message_ids: Sequence[str]) -> None:
        """Mark each message failed; an error on one message never stops the others."""
        for message_id in message_ids:
            try:
                self._client.set_status(message_id, Status.FAILED)
            except Exception:
                _log.exception("[bridge] marking message failed failed message_id=%s", message_id)

    def _history(self, conversation_id: str) -> tuple[HistoryMessage, ...]:
        return tuple(
            HistoryMessage(role=str(t.get("role")), text=str(t.get("content") or ""), persona_id=t.get("persona"))
            for t in session_store.load_turns(conversation_id)
            if t.get("kind") == "turn"
        )

    def _post(
        self,
        text: str,
        space: str,
        thread: str | None,
        extra: Mapping[str, Any] | None,
    ) -> str | None:
        if extra is not None:
            return self._client.post(text, space, thread, extra=extra)
        return self._client.post(text, space, thread)

    def _post_recovery(
        self,
        text: str,
        space: str,
        thread: str | None,
        extra: Mapping[str, Any] | None,
    ) -> str | None:
        """Post with ``extra``; post once more without it when that fails."""
        if extra is None:
            return self._post(text, space, thread, None)
        try:
            posted = self._post(text, space, thread, extra)
        except ValueError:
            posted = None
        if posted:
            return posted
        _log.debug("[bridge] recovery post with options failed; posting without them")
        return self._post(text, space, thread, None)

    @staticmethod
    def _holds_tool_call(body: str) -> bool:
        from mltgnt.skill.command_tools import split_tool_call

        # One extra closing fence makes a block with a missing closing fence match too.
        return split_tool_call(body + "\n```")[1] is not None

    def _set_status(self, message_ids: Sequence[str], status: Status) -> None:
        for message_id in message_ids:
            self._client.set_status(message_id, status)

    def _apply_reaction(self, message_ids: Sequence[str], reaction: str | None) -> None:
        if not reaction or not message_ids:
            return
        target = message_ids[-1]
        if not self._client.react(target, reaction):
            _log.debug("[bridge] reaction failed message_id=%s name=%s", target, reaction)

    def _run_turn(self, space: str, turn: TurnInput, message_ids: Sequence[str]) -> TurnResult | None:
        """One handler call; never raises. Only a successfully delegated task leaves the conversation running."""
        from mltgnt.bridges import ghdag_bridge

        turn_uid = f"turn-{uuid4().hex}"
        try:
            session_store.append_turn(turn.conversation_id, "user", turn.text)
            turn = self._hooks.run_before_dispatch(turn)
            thread = id_map.resolve(turn.conversation_id)[1]
            in_flight: dict[str, Any] = {
                "state": "in_flight",
                "space": space,
                "thread": thread,
                "conversation_id": turn.conversation_id,
                "message_ids": list(message_ids),
                "persona_id": turn.persona_id,
                "pid": os.getpid(),
                "process_token": _PROCESS_TOKEN,
            }
            self._pending.save(turn_uid, in_flight)

            def on_enqueued(task: ghdag_bridge.EnqueuedTask) -> None:
                record = self._pending.load(turn_uid)
                if record is None:
                    return
                updated = dict(record)
                updated["task"] = {
                    "uuid": task.uuid,
                    "jobs_dir": str(task.jobs_dir),
                    "exec_done_dir": str(task.exec_done_dir),
                    "deadline": task.deadline,
                }
                self._pending.save(turn_uid, updated)

            def on_display(options: dict[str, str]) -> None:
                record = self._pending.load(turn_uid)
                if record is None:
                    return
                updated = dict(record)
                updated["post_options"] = dict(options)
                self._pending.save(turn_uid, updated)

            with ghdag_bridge.task_listener(on_enqueued), display_listener(on_display):
                try:
                    result = self._handler.handle(turn)
                except Exception:
                    _log.exception(
                        "[bridge] handler failed conversation_id=%s", turn.conversation_id
                    )
                    self._mark_failed(message_ids)
                    return None
            self._apply_reaction(message_ids, result.reaction)
            if result.kind == "task":
                if not result.task_ref:
                    _log.error(
                        "[bridge] task result without task_ref conversation_id=%s",
                        turn.conversation_id,
                    )
                    self._mark_failed(message_ids)
                    return result
                pending_record: dict[str, Any] = {
                    "state": "running",
                    "space": space,
                    "thread": thread,
                    "conversation_id": turn.conversation_id,
                    "message_ids": list(message_ids),
                    "persona_id": turn.persona_id,
                }
                if result.post_options is not None:
                    pending_record["post_options"] = result.post_options
                self._pending.save(result.task_ref, pending_record)
                # The task record is saved: the conversation stays running until the result is delivered.
                try:
                    self._set_status(message_ids, Status.WORKING)
                except Exception:
                    _log.exception(
                        "[bridge] marking messages working failed conversation_id=%s",
                        turn.conversation_id,
                    )
                return result
            reply_text = strip_leading_source_marker(result.text)
            if result.posted_message_id is not None:
                posted: str | None = result.posted_message_id
            else:
                try:
                    posted = self._post(reply_text, space, thread, result.post_options)
                except ValueError:
                    _log.error(
                        "[bridge] reply post rejected conversation_id=%s",
                        turn.conversation_id,
                    )
                    self._mark_failed(message_ids)
                    return result
            # From here on a reply may already be posted: errors are logged, never retried.
            if posted:
                try:
                    session_store.append_turn(
                        turn.conversation_id, "assistant", reply_text, turn.persona_id
                    )
                except Exception:
                    _log.exception(
                        "[bridge] appending the assistant turn failed conversation_id=%s",
                        turn.conversation_id,
                    )
                try:
                    self._set_status(message_ids, Status.DONE)
                except Exception:
                    _log.exception(
                        "[bridge] marking the turn done failed conversation_id=%s",
                        turn.conversation_id,
                    )
            else:
                try:
                    _log.error(
                        "[bridge] reply post failed conversation_id=%s", turn.conversation_id
                    )
                    self._mark_failed(message_ids)
                except Exception:
                    _log.exception(
                        "[bridge] finishing the turn failed conversation_id=%s",
                        turn.conversation_id,
                    )
            try:
                self._hooks.run_after_post(result, posted)
            except Exception:
                _log.exception(
                    "[bridge] after_post hooks failed conversation_id=%s", turn.conversation_id
                )
            return result
        except Exception:
            _log.exception("[bridge] turn failed conversation_id=%s", turn.conversation_id)
            self._mark_failed(message_ids)
            return None
        finally:
            try:
                self._pending.delete(turn_uid)
            except OSError:
                _log.exception("[bridge] deleting the in-flight record failed uid=%s", turn_uid)

    def _recover_in_flight(self) -> None:
        """Resume or close turns that were in flight when a previous daemon died."""
        from mltgnt.bridges import ghdag_bridge

        language = self._config.language
        my_pid = os.getpid()
        for uid, record in self._pending.items():
            if record.get("state") != "in_flight":
                continue
            pid = record.get("pid")
            if pid == my_pid:
                if record.get("process_token") == _PROCESS_TOKEN:
                    continue
                # Same pid, other token: a record of an earlier process; recover it.
            elif isinstance(pid, int) and self._process_alive(pid):
                continue
            claimed: dict[str, Any] | None = None
            space = ""
            conversation_id = ""
            try:
                claimed = self._pending.consume(uid)
                if claimed is None:
                    continue
                space = str(claimed.get("space") or "")
                thread = claimed.get("thread") or None
                conversation_id = str(claimed.get("conversation_id") or "")
                message_ids = [str(m) for m in claimed.get("message_ids") or [] if m]
                options = claimed.get("post_options")
                if options is not None and not isinstance(options, dict):
                    _log.warning(
                        "[bridge] in-flight post_options is not a dict uid=%s; ignoring them", uid
                    )
                    options = None
                task_info = claimed.get("task")
                recovered = False
                if isinstance(task_info, dict):
                    task_uuid = task_info.get("uuid")
                    jobs_dir_raw = task_info.get("jobs_dir")
                    exec_done_raw = task_info.get("exec_done_dir")
                    deadline = task_info.get("deadline")
                    if (
                        isinstance(task_uuid, str)
                        and isinstance(jobs_dir_raw, str)
                        and isinstance(exec_done_raw, str)
                        and isinstance(deadline, (int, float))
                    ):
                        remaining = float(deadline) - time.time()
                        outcome = ghdag_bridge.wait_job(
                            task_uuid,
                            Path(jobs_dir_raw),
                            Path(exec_done_raw),
                            timeout=remaining,
                        )
                        if outcome.outcome == "ok" and self._holds_tool_call(outcome.body):
                            _log.error(
                                "[bridge] recovered output holds a tool call task=%s conversation_id=%s",
                                task_uuid,
                                conversation_id,
                            )
                        elif outcome.outcome == "ok":
                            running_record: dict[str, Any] = {
                                "state": "running",
                                "space": space,
                                "thread": thread,
                                "conversation_id": conversation_id,
                                "message_ids": message_ids,
                                "persona_id": claimed.get("persona_id"),
                            }
                            if options is not None:
                                running_record["post_options"] = options
                            self._pending.save(task_uuid, running_record)
                            self._deliver(task_uuid, outcome.body, plain_retry=True)
                            recovered = True
                if not recovered:
                    self._post_recovery(language.turn_interrupted_text, space, thread, options)
                    self._set_status(message_ids, Status.FAILED)
                    self.release(space, conversation_id)
            except Exception:
                _log.exception("[bridge] in-flight recovery failed uid=%s", uid)
                if claimed is not None:
                    try:
                        self.release(space, conversation_id)
                    except Exception:
                        _log.exception("[bridge] release after failed recovery failed uid=%s", uid)

    @staticmethod
    def _process_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def release(self, space: str, conversation_id: str) -> None:
        """Release a stuck conversation after the bridge process restarts.

        Call when a conversation was left in the ``running`` state (for example after
        the host process crashed) so queued messages can be processed as the next
        turn. Do not call while a turn is actively executing on this conversation:
        that races with ``thread_queue.finish_turn`` and the in-flight turn.
        """
        while True:
            entries = thread_queue.finish_turn(conversation_id)
            if entries is None:
                return
            message_ids = [str(e.get("ts")) for e in entries if e.get("ts")]
            try:
                thread_reactions.acknowledge_drained(self._client, message_ids)
                turn = TurnInput(
                    conversation_id=conversation_id,
                    text=thread_queue.build_composite_instruction(entries),
                    attachments=thread_queue.drained_attachments(entries),
                    history=self._history(conversation_id),
                    author_id=thread_queue.drained_author(entries),
                )
            except Exception:
                _log.exception("[bridge] building the drained turn failed conversation_id=%s", conversation_id)
                self._mark_failed(message_ids)
                continue
            result = self._run_turn(space, turn, message_ids)
            if result is not None and result.kind == "task" and result.task_ref:
                return
