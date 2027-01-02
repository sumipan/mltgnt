"""Hub media client / subscriber settings (stdlib only; no FastAPI import)."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mltgnt.exceptions import MediaConfigError
from mltgnt.media._core.config import MediaConfig
from mltgnt.media.hub.guard import GuardConfig

__all__ = ["HubMediaConfig"]

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_CLIENT_ROOM_KEYS = frozenset({"name", "auto_reply"})
_HUB_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def _default_outbound_filter(text: str) -> str | None:
    return text


def _validate_identifier(value: str, *, field: str) -> str:
    if not _IDENTIFIER_RE.fullmatch(value):
        raise MediaConfigError(f"invalid {field}: {value!r}", hint=f"field: {'rooms' if field == 'room' else field}")
    if ".." in value:
        raise MediaConfigError(f"invalid {field}: {value!r}", hint=f"field: {'rooms' if field == 'room' else field}")
    return value


def _validate_space_prefix(value: str) -> str:
    if not value:
        raise MediaConfigError("space_prefix must not be empty", hint="field: space_prefix")
    if ":" in value or "/" in value or any(ord(c) < 32 for c in value):
        raise MediaConfigError(f"invalid space_prefix: {value!r}", hint="field: space_prefix")
    return value


def _validate_hub_url(value: str) -> str:
    if not _HUB_URL_RE.match(value):
        raise MediaConfigError(f"invalid hub_url: {value!r}", hint="field: hub_url")
    return value.rstrip("/")


def _validate_rooms(
    rooms: tuple[str | Mapping[str, Any], ...],
) -> tuple[tuple[str, ...], frozenset[str]]:
    if not rooms:
        raise MediaConfigError("rooms must not be empty", hint="field: rooms")
    out: list[str] = []
    no_reply: set[str] = set()
    seen: set[str] = set()
    for item in rooms:
        auto_reply = True
        if isinstance(item, str):
            room = item
        elif isinstance(item, Mapping):
            unexpected = sorted(str(k) for k in item if k not in _CLIENT_ROOM_KEYS)
            if unexpected:
                raise MediaConfigError(f"unexpected room fields: {', '.join(unexpected)}", hint="field: rooms")
            name = item.get("name")
            if not isinstance(name, str):
                raise MediaConfigError("room mapping requires a string 'name'", hint="field: rooms")
            room = name
            auto_reply = item.get("auto_reply", True)
            if not isinstance(auto_reply, bool):
                raise MediaConfigError(f"room auto_reply must be a bool: {room!r}", hint="field: rooms")
        else:
            raise MediaConfigError(f"invalid room entry: {item!r}", hint="field: rooms")
        _validate_identifier(room, field="room")
        if room in seen:
            raise MediaConfigError(f"duplicate room: {room!r}", hint="field: rooms")
        seen.add(room)
        out.append(room)
        if not auto_reply:
            no_reply.add(room)
    return tuple(out), frozenset(no_reply)


@dataclass(frozen=True)
class HubMediaConfig(MediaConfig):
    """Connect a host to a remote hub (poll + post over HTTP)."""

    hub_url: str = field(kw_only=True)
    host_id: str = field(kw_only=True)
    token_env: str = field(kw_only=True)
    rooms: tuple[str | Mapping[str, Any], ...] = field(kw_only=True)
    no_reply_rooms: frozenset[str] = field(init=False, default=frozenset())
    cursor_dir: Path | None = field(default=None, kw_only=True)
    poll_interval_sec: float = field(default=2.0, kw_only=True)
    space_prefix: str = field(default="hub.", kw_only=True)
    guard: GuardConfig = field(default_factory=GuardConfig, kw_only=True)
    outbound_filter: Callable[[str], str | None] | None = field(
        default=None,
        hash=False,
        compare=False,
        kw_only=True,
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "hub_url", _validate_hub_url(self.hub_url))
        _validate_identifier(self.host_id, field="host_id")
        if not isinstance(self.token_env, str) or not self.token_env:
            raise MediaConfigError("token_env must be a non-empty string", hint="field: token_env")
        names, no_reply = _validate_rooms(self.rooms)
        object.__setattr__(self, "rooms", names)
        object.__setattr__(self, "no_reply_rooms", no_reply)
        object.__setattr__(self, "space_prefix", _validate_space_prefix(self.space_prefix))
        if self.poll_interval_sec <= 0:
            raise MediaConfigError("poll_interval_sec must be positive", hint="field: poll_interval_sec")
        if self.outbound_filter is None:
            object.__setattr__(self, "outbound_filter", _default_outbound_filter)

    def auto_reply(self, room: str) -> bool:
        """False when ``room`` only delivers inbound hooks and starts no turn."""
        return room not in self.no_reply_rooms

    @property
    def resolved_cursor_dir(self) -> Path:
        if self.cursor_dir is not None:
            return self.cursor_dir
        return self.state_dir / "hub-cursors"
