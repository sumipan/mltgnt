"""Ask posting and reaction handling."""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any, Protocol

from mltgnt.ask.store import Ask, AskInputError, AskOption, AskStore
from mltgnt.config.language import LanguagePack, get_language_pack
from mltgnt.interfaces.media import MediaClient


class _Reaction(Protocol):
    @property
    def message_id(self) -> str: ...

    @property
    def name(self) -> str: ...

    @property
    def author(self) -> str: ...

    @property
    def from_bot(self) -> bool: ...

_log = logging.getLogger(__name__)

_NUMBER_STAMPS = ("one", "two", "three", "four", "five")

AskReceiver = Callable[[Ask], None]

def _assign_user_stamps(count: int) -> tuple[str, ...]:
    if count == 1:
        return ("white_check_mark",)
    return _NUMBER_STAMPS[:count]


def _validate_post_args(
    options: Sequence[AskOption],
    now: datetime,
    expires_at: datetime,
) -> None:
    if now.tzinfo is None or expires_at.tzinfo is None:
        raise AskInputError(
            "now and expires_at must be timezone-aware",
            hint="pass aware datetimes, for example datetime.now(timezone.utc)",
        )
    if not options or len(options) >= 6:
        raise AskInputError(
            "options must contain between 1 and 5 items",
            hint="pass 1 to 5 AskOption values",
        )
    seen: set[str] = set()
    for option in options:
        if not option.key:
            raise AskInputError(
                "option key must be a non-empty string",
                hint="give every AskOption a non-empty key",
            )
        if option.key == "cancel":
            raise AskInputError(
                'option key must not be "cancel"',
                hint='rename the option; "cancel" is reserved for the cancel stamp',
            )
        if option.key in seen:
            raise AskInputError(
                "option keys must be unique",
                hint="give every AskOption a different key",
            )
        seen.add(option.key)
    if expires_at <= now:
        raise AskInputError(
            "expires_at must be after now",
            hint="set expires_at later than now",
        )


def _option_label(ask: Ask, key: str) -> str:
    for option in ask.options:
        if option.key == key:
            return option.label
    return key


def _call_receivers(receivers: Sequence[AskReceiver], ask: Ask) -> None:
    for receiver in receivers:
        try:
            receiver(ask)
        except Exception as exc:
            _log.warning(
                "ask receiver raised; fix the ask receiver: %s",
                exc,
            )


def post_ask(
    client: MediaClient,
    store: AskStore,
    *,
    space: str,
    thread: str | None,
    text: str,
    options: Sequence[AskOption],
    now: datetime,
    expires_at: datetime,
    audience: Sequence[str] = (),
    payload: Any = None,
    language: LanguagePack | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Ask | None:
    _validate_post_args(options, now, expires_at)
    if language is None:
        language = get_language_pack()
    user_stamps = _assign_user_stamps(len(options))
    full_options = tuple(options) + (
        AskOption("cancel", language.ask_cancel_label),
    )
    full_stamps = user_stamps + ("x",)
    lines = [
        language.ask_option_line.format(stamp=stamp, label=opt.label)
        for stamp, opt in zip(full_stamps, full_options, strict=True)
    ]
    body = text + "\n\n" + "\n".join(lines)
    if extra is not None:
        message_id = client.post(body, space, thread, extra=extra)
    else:
        message_id = client.post(body, space, thread)
    if message_id is None:
        return None
    for stamp in full_stamps:
        if not client.react(message_id, stamp):
            client.update(message_id, language.ask_unsupported_text)
            return None
    ask = Ask(
        message_id=message_id,
        space=space,
        thread=thread,
        text=body,
        options=full_options,
        stamps=full_stamps,
        audience=tuple(audience),
        created_at=now,
        expires_at=expires_at,
        payload=payload,
    )
    store.add(ask)
    return ask


def answer_from_reaction(
    reaction: _Reaction,
    *,
    client: MediaClient,
    store: AskStore,
    receivers: Sequence[AskReceiver],
    now: datetime,
    language: LanguagePack | None = None,
) -> Ask | None:
    if reaction.from_bot:
        return None
    if language is None:
        language = get_language_pack()
    answered = store.answer(
        reaction.message_id, reaction.name, reaction.author, now
    )
    if answered is None:
        return None
    label = _option_label(answered, answered.answer_key or "")
    updated_text = answered.text + "\n" + language.ask_answered_line.format(
        label=label
    )
    client.update(answered.message_id, updated_text)
    _call_receivers(receivers, answered)
    return answered


def expire_asks(
    *,
    client: MediaClient,
    store: AskStore,
    receivers: Sequence[AskReceiver],
    now: datetime,
    language: LanguagePack | None = None,
) -> tuple[Ask, ...]:
    if language is None:
        language = get_language_pack()
    expired = store.expire(now)
    for ask in expired:
        updated_text = ask.text + "\n" + language.ask_expired_line
        client.update(ask.message_id, updated_text)
        _call_receivers(receivers, ask)
    return expired
