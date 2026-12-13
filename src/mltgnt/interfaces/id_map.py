"""Opaque conversation and message id <-> (space, part) mapping.

Only media implementations split a conversation id or message id; everything
inward treats them as opaque strings.
"""

from __future__ import annotations

__all__ = [
    "resolve",
    "resolve_message_id",
    "storage_key",
    "to_conversation_id",
    "to_message_id",
]

_SEP = ":"

_ENCODE_SPECIAL = frozenset("%/-:\\")
_CONTROL_MAX = 0x1F


def _join(space: str, rest: str, rest_label: str) -> str:
    if not space or _SEP in space:
        raise ValueError(f"invalid space: {space!r}")
    if not rest:
        raise ValueError(f"invalid {rest_label}: {rest!r}")
    return f"{space}{_SEP}{rest}"


def _split(value: str, label: str) -> tuple[str, str]:
    space, sep, rest = value.partition(_SEP)
    if not sep or not space or not rest:
        raise ValueError(f"invalid {label}: {value!r}")
    return space, rest


def to_conversation_id(space: str, thread: str) -> str:
    """Build an opaque conversation id from a space and a thread id."""
    return _join(space, thread, "thread")


def resolve(conversation_id: str) -> tuple[str, str]:
    """Split a conversation id back into ``(space, thread)``. Raise ValueError if malformed."""
    return _split(conversation_id, "conversation_id")


def to_message_id(space: str, native_id: str) -> str:
    """Build a message id ``<space>:<native_id>`` from posting location and media id."""
    return _join(space, native_id, "native_id")


def resolve_message_id(message_id: str, *, space: str | None = None) -> tuple[str, str]:
    """Split a message id into ``(space, native_id)``.

    Without ``space``, split on the first ``:``. With ``space`` (the posting
    location), strip a leading ``<space>:`` if present; otherwise treat the full
    ``message_id`` as the native id.
    """
    if space is not None:
        if not space or _SEP in space:
            raise ValueError(f"invalid space: {space!r}")
        prefix = f"{space}{_SEP}"
        if message_id.startswith(prefix):
            native_id = message_id[len(prefix) :]
        else:
            native_id = message_id
        if not native_id:
            raise ValueError(f"invalid native_id: {native_id!r}")
        canonical = to_message_id(space, native_id)
        return _split(canonical, "message_id")
    return _split(message_id, "message_id")


def _encode_part(part: str) -> str:
    out: list[str] = []
    for index, char in enumerate(part):
        code = ord(char)
        if code <= _CONTROL_MAX or code == 0x7F or char in _ENCODE_SPECIAL:
            out.append(f"%{code:02X}")
        elif index == 0 and char == ".":
            out.append("%2E")
        else:
            out.append(char)
    return "".join(out)


def _decode_part(encoded: str) -> str:
    out: list[str] = []
    index = 0
    length = len(encoded)
    while index < length:
        if encoded[index] == "%":
            if index + 2 >= length:
                raise ValueError(f"invalid escape in {encoded!r}")
            hex_digits = encoded[index + 1 : index + 3]
            if len(hex_digits) != 2 or any(c not in "0123456789ABCDEF" for c in hex_digits):
                raise ValueError(f"invalid escape in {encoded!r}")
            out.append(chr(int(hex_digits, 16)))
            index += 3
        else:
            out.append(encoded[index])
            index += 1
    return "".join(out)


def storage_key(conversation_id: str) -> str:
    """Directory-safe reversible key for per-thread state."""
    space, thread = resolve(conversation_id)
    key = f"{_encode_part(space)}-{_encode_part(thread)}"
    if not key or key.startswith(".") or "/" in key or "\\" in key:
        raise ValueError(f"cannot build storage key for conversation_id: {conversation_id!r}")
    return key


def conversation_id_from_storage_key(key: str) -> str:
    """Decode a storage key back to a conversation id."""
    separator = key.find("-")
    if separator <= 0 or separator >= len(key) - 1:
        raise ValueError(f"invalid storage key: {key!r}")
    space = _decode_part(key[:separator])
    thread = _decode_part(key[separator + 1 :])
    conversation_id = to_conversation_id(space, thread)
    if storage_key(conversation_id) != key:
        raise ValueError(f"invalid storage key: {key!r}")
    return conversation_id
