"""Host hook points around one media turn.

All hooks only notify; none can stop a turn or replace its input. Hooks of one
kind run in registration order, and an exception from any hook is logged and
ignored: later hooks and the turn itself keep going. An ``on_inbound`` hook that
returns ``True`` or a ``before_dispatch`` hook that returns a changed
:class:`TurnInput` logs an error and has no effect. ``on_reaction`` runs for a
message reaction (:class:`MediaReaction`) and does not start a turn.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.media._core.types import MediaEvent, MediaReaction

__all__ = ["AfterPost", "BeforeDispatch", "HookRegistry", "OnInbound", "OnReaction", "OnResult"]

_log = logging.getLogger(__name__)

OnInbound = Callable[[MediaEvent], None]
BeforeDispatch = Callable[[TurnInput], None]
AfterPost = Callable[[TurnResult, "str | None"], None]
OnResult = Callable[[str, str], None]
OnReaction = Callable[[MediaReaction], None]


def _hook_name(fn: object) -> str:
    return f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', repr(fn))}"


class HookRegistry:
    """``on_inbound`` / ``before_dispatch`` / ``after_post`` / ``on_result`` / ``on_reaction`` hooks.

    Registration methods return the function, so they also work as decorators.
    Hooks only notify: they cannot stop a turn or replace its input.
    """

    def __init__(self) -> None:
        self._on_inbound: list[OnInbound] = []
        self._before_dispatch: list[BeforeDispatch] = []
        self._after_post: list[AfterPost] = []
        self._on_result: list[OnResult] = []
        self._on_reaction: list[OnReaction] = []

    def on_inbound(self, fn: OnInbound) -> OnInbound:
        self._on_inbound.append(fn)
        return fn

    def before_dispatch(self, fn: BeforeDispatch) -> BeforeDispatch:
        self._before_dispatch.append(fn)
        return fn

    def after_post(self, fn: AfterPost) -> AfterPost:
        self._after_post.append(fn)
        return fn

    def on_result(self, fn: OnResult) -> OnResult:
        self._on_result.append(fn)
        return fn

    def on_reaction(self, fn: OnReaction) -> OnReaction:
        self._on_reaction.append(fn)
        return fn

    def run_on_inbound(self, event: MediaEvent) -> None:
        """Run every ``on_inbound`` hook in registration order; errors are logged and ignored."""
        for fn in list(self._on_inbound):
            try:
                result: object = fn(event)
            except Exception as exc:
                _log.exception(
                    "[hooks] on_inbound %s raised %s: %s (conversation=%s message=%s)",
                    _hook_name(fn),
                    type(exc).__name__,
                    exc,
                    event.conversation_id,
                    event.message_id,
                )
                continue
            if result is True:
                _log.error(
                    "[hooks] on_inbound %s returned True; the return value no longer stops the turn. "
                    "Decide before calling MediaBridge.handle_event, or use auto_reply=False",
                    _hook_name(fn),
                )

    def run_before_dispatch(self, turn: TurnInput) -> None:
        """Run every ``before_dispatch`` hook in registration order; errors are logged and ignored."""
        for fn in list(self._before_dispatch):
            try:
                result: object = fn(turn)
            except Exception as exc:
                _log.exception(
                    "[hooks] before_dispatch %s raised %s: %s (conversation=%s message=%s)",
                    _hook_name(fn),
                    type(exc).__name__,
                    exc,
                    turn.conversation_id,
                    turn.message_id,
                )
                continue
            if isinstance(result, TurnInput) and result != turn:
                _log.error(
                    "[hooks] before_dispatch %s returned a changed TurnInput; it no longer replaces "
                    "the turn input. Change the input inside TurnHandler.handle",
                    _hook_name(fn),
                )

    def run_after_post(self, result: TurnResult, message_id: str | None) -> None:
        for fn in list(self._after_post):
            try:
                fn(result, message_id)
            except Exception:
                _log.exception("[hooks] after_post %r failed", fn)

    def run_on_result(self, uid: str, body: str) -> None:
        for fn in list(self._on_result):
            try:
                fn(uid, body)
            except Exception:
                _log.exception("[hooks] on_result %r failed", fn)

    def run_on_reaction(self, reaction: MediaReaction) -> None:
        for fn in list(self._on_reaction):
            try:
                fn(reaction)
            except Exception:
                _log.exception("[hooks] on_reaction %r failed", fn)
