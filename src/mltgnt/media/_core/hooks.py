"""Host hook points around one media turn.

``on_reaction`` runs for a message reaction (:class:`MediaReaction`) and does
not start a turn. Hooks of one kind run in registration order.

An exception from an ``on_inbound`` hook is logged, and the later ``on_inbound``
hooks still run, but the event then counts as handled, so no turn is started.
For ``before_dispatch``, ``after_post``, ``on_result`` and ``on_reaction`` an
exception is logged and ignored: later hooks and the turn itself keep going.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.media._core.types import MediaEvent, MediaReaction

__all__ = ["AfterPost", "BeforeDispatch", "HookRegistry", "OnInbound", "OnReaction", "OnResult"]

_log = logging.getLogger(__name__)

# True stops the turn (the host handled the input itself)
OnInbound = Callable[[MediaEvent], bool]
BeforeDispatch = Callable[[TurnInput], TurnInput]
AfterPost = Callable[[TurnResult, "str | None"], None]
OnResult = Callable[[str, str], None]
OnReaction = Callable[[MediaReaction], None]


class HookRegistry:
    """``on_inbound`` / ``before_dispatch`` / ``after_post`` / ``on_result`` / ``on_reaction`` hooks.

    Registration methods return the function, so they also work as decorators.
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

    def run_on_inbound(self, event: MediaEvent) -> bool:
        """True when the event counts as handled (no turn is started).

        Hooks run in registration order. The first hook that returns True stops
        the loop, unless an earlier hook raised. A raising hook is logged (one
        error record) and the loop goes on, also past a later hook that returns
        True. After the loop the result is True if any hook raised, else False.
        """
        failed = False
        for fn in list(self._on_inbound):
            try:
                handled = fn(event) is True
            except Exception as exc:
                failed = True
                _log.exception(
                    "[hooks] on_inbound %s.%s raised %s: %s (conversation=%s message=%s); turn not started",
                    getattr(fn, "__module__", "?"),
                    getattr(fn, "__qualname__", repr(fn)),
                    type(exc).__name__,
                    exc,
                    event.conversation_id,
                    event.message_id,
                )
                continue
            if handled and not failed:
                return True
        return failed

    def run_before_dispatch(self, turn: TurnInput) -> TurnInput:
        """Pass ``turn`` through each hook; a failing or non-TurnInput hook leaves it unchanged."""
        for fn in list(self._before_dispatch):
            try:
                replaced = fn(turn)
            except Exception:
                _log.exception("[hooks] before_dispatch %r failed", fn)
                continue
            if isinstance(replaced, TurnInput):
                turn = replaced
            else:
                _log.warning(
                    "[hooks] before_dispatch %r returned %s; ignored — return TurnInput",
                    fn,
                    type(replaced).__name__,
                )
        return turn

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
