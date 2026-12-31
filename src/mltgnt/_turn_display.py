"""Internal channel from the persona turn handler to the media bridge.

``PersonaTurnHandler`` announces the persona's post options before the LLM runs;
``MediaBridge`` listens and stores them in the in-flight record so a recovered
turn can be posted with the persona display. ``mltgnt.agent`` must not import
``mltgnt.media``, so this private top-level module is the shared meeting point.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_log = logging.getLogger(__name__)

_listener: ContextVar[Callable[[dict[str, str]], None] | None] = ContextVar(
    "mltgnt_turn_display_listener", default=None
)


@contextmanager
def display_listener(callback: Callable[[dict[str, str]], None]) -> Iterator[None]:
    """Receive announced display options while the block runs."""
    token = _listener.set(callback)
    try:
        yield
    finally:
        _listener.reset(token)


def announce_display(options: Mapping[str, str]) -> None:
    """Pass ``options`` to the active listener; no-op without one or when empty."""
    callback = _listener.get()
    if callback is None or not options:
        return
    try:
        callback(dict(options))
    except Exception:
        _log.exception("[turn_display] listener failed; the turn goes on without stored options")


def persona_post_options(fm: Any) -> dict[str, str]:
    """Map persona frontmatter (``PersonaFM``) to post options."""
    options: dict[str, str] = {}
    if fm.slack_username is not None:
        options["username"] = fm.slack_username
    if fm.slack_icon_emoji is not None:
        options["icon_emoji"] = fm.slack_icon_emoji
    if fm.slack_icon_url is not None:
        options["icon_url"] = fm.slack_icon_url
    return options
