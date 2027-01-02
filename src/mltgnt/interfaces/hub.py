"""Hub envelope types and transport boundary (no media-layer imports)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from mltgnt.exceptions import HubMessageError
from mltgnt.interfaces.media import Status
from mltgnt.interfaces.turn import Attachment

__all__ = [
    "HUMAN_PERSONA_AUTHOR",
    "HubAddress",
    "HubDisplay",
    "HubMessage",
    "HubTransport",
    "format_author",
    "parse_author",
    "split_sender_prefix",
    "HubRevision",
    "format_sender_prefix",
    "validate_identifier",
]

HUMAN_PERSONA_AUTHOR = "user"

_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_HUB_KINDS = frozenset({"message", "status", "update"})
_REVISION_KINDS = frozenset({"update", "status"})
_STATUS_VALUES = frozenset(m.value for m in Status)
_DISPLAY_NAME_MAX = 80
_ICON_URL_MAX = 2048
_DISPLAY_KEYS = frozenset({"name", "icon_url"})
_POST_BODY_KEYS = frozenset(
    {
        "id",
        "room",
        "thread",
        "sender",
        "to",
        "text",
        "attachments",
        "hop",
        "origin_id",
        "kind",
        "status",
        "display",
    }
)
_PATCH_BODY_KEYS = frozenset({"kind", "text", "status"})
_ADDRESS_KEYS = frozenset({"host", "persona"})
_ATTACHMENT_KEYS = frozenset({"name", "content_type", "uri"})

_IDENTIFIER_HINT = "use 1-64 characters from A-Z a-z 0-9 . _ -, starting with a letter or digit, and no '..'"
_PERSONA_HINT = "use 1-64 characters with no '/', ':', '[', ']' or control characters, and not the reserved name 'user'"
_AUTHOR_HINT = "use '<host>/<persona>', or '<host>/user' for a human"
_ADDRESS_HINT = "use a mapping with 'host' (identifier) and optional 'persona'; no other keys"
_ATTACHMENT_HINT = "use a list of mappings with string 'name', 'content_type' and 'uri'"
_KIND_HINT = "kind must be one of " + ", ".join(sorted(_HUB_KINDS))
_STATUS_HINT = "status must be one of " + ", ".join(m.value for m in Status)


def validate_identifier(value: str, *, field: str) -> str:
    if not _IDENTIFIER_RE.fullmatch(value):
        raise HubMessageError(f"invalid {field}: {value!r}", hint=f"{field}: {_IDENTIFIER_HINT}")
    if ".." in value:
        raise HubMessageError(f"invalid {field}: {value!r}", hint=f"{field}: {_IDENTIFIER_HINT}")
    return value


def _validate_persona(value: str) -> str:
    if not value or len(value) > 64:
        raise HubMessageError(f"invalid persona: {value!r}", hint=_PERSONA_HINT)
    if "/" in value or ":" in value or any(ord(c) < 32 for c in value):
        raise HubMessageError(f"invalid persona: {value!r}", hint=_PERSONA_HINT)
    if "[" in value or "]" in value:
        raise HubMessageError(f"invalid persona: {value!r}", hint=_PERSONA_HINT)
    if value == HUMAN_PERSONA_AUTHOR:
        raise HubMessageError(f"invalid persona: {value!r}", hint=_PERSONA_HINT)
    return value


def format_author(address: HubAddress) -> str:
    if address.persona is not None:
        return f"{address.host}/{address.persona}"
    return f"{address.host}/{HUMAN_PERSONA_AUTHOR}"


def parse_author(author: str) -> HubAddress:
    if "/" not in author:
        raise HubMessageError(f"invalid author: {author!r}", hint=_AUTHOR_HINT)
    host, tail = author.split("/", 1)
    validate_identifier(host, field="host")
    if tail == HUMAN_PERSONA_AUTHOR:
        return HubAddress(host, None)
    _validate_persona(tail)
    return HubAddress(host, tail)


def format_sender_prefix(address: HubAddress) -> str:
    return f"[{format_author(address)}] "


def split_sender_prefix(text: str) -> tuple[HubAddress, str] | None:
    if not text.startswith("["):
        return None
    close = text.find("] ")
    if close < 0:
        return None
    inner = text[1:close]
    try:
        address = parse_author(inner)
    except ValueError:
        return None
    return address, text[close + 2 :]


def _address_to_mapping(addr: HubAddress) -> dict[str, Any]:
    out: dict[str, Any] = {"host": addr.host}
    if addr.persona is not None:
        out["persona"] = addr.persona
    return out


def _attachment_to_mapping(att: Attachment) -> dict[str, Any]:
    item: dict[str, Any] = {"name": att.name}
    if att.content_type is not None:
        item["content_type"] = att.content_type
    if att.uri is not None:
        item["uri"] = att.uri
    return item


def _attachments_from_post_body(items: Any) -> tuple[Attachment, ...]:
    if items is None:
        return ()
    if not isinstance(items, list):
        raise HubMessageError("attachments must be a list", hint=_ATTACHMENT_HINT)
    out: list[Attachment] = []
    for item in items:
        if not isinstance(item, dict):
            raise HubMessageError("invalid attachments", hint=_ATTACHMENT_HINT)
        if set(item) - _ATTACHMENT_KEYS:
            raise HubMessageError("unexpected attachment fields", hint=_ATTACHMENT_HINT)
        name = item.get("name")
        if not isinstance(name, str):
            raise HubMessageError("invalid attachments", hint=_ATTACHMENT_HINT)
        content_type = item.get("content_type")
        uri = item.get("uri")
        if content_type is not None and not isinstance(content_type, str):
            raise HubMessageError("invalid attachments", hint=_ATTACHMENT_HINT)
        if uri is not None and not isinstance(uri, str):
            raise HubMessageError("invalid attachments", hint=_ATTACHMENT_HINT)
        out.append(
            Attachment(
                name=name,
                content_type=content_type,
                uri=uri,
            )
        )
    return tuple(out)


def _address_from_post_body(data: Any, *, field: str) -> HubAddress | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise HubMessageError(f"invalid {field}", hint=f"{field}: {_ADDRESS_HINT}")
    if set(data) - _ADDRESS_KEYS:
        raise HubMessageError(f"unexpected {field} fields", hint=f"{field}: {_ADDRESS_HINT}")
    host = data.get("host")
    if not isinstance(host, str):
        raise HubMessageError(f"invalid {field}", hint=f"{field}: {_ADDRESS_HINT}")
    persona = data.get("persona")
    if persona is not None and not isinstance(persona, str):
        raise HubMessageError(f"invalid {field}", hint=f"{field}: {_ADDRESS_HINT}")
    return HubAddress(host, persona)


def _mapping_to_address(data: Any) -> HubAddress | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise HubMessageError(f"invalid address mapping: {data!r}", hint=_ADDRESS_HINT)
    host = data.get("host")
    if not isinstance(host, str):
        raise HubMessageError(f"invalid address mapping: {data!r}", hint=_ADDRESS_HINT)
    persona = data.get("persona")
    if persona is not None and not isinstance(persona, str):
        raise HubMessageError(f"invalid address mapping: {data!r}", hint=_ADDRESS_HINT)
    return HubAddress(host, persona)


@dataclass(frozen=True)
class HubAddress:
    host: str
    persona: str | None

    def __post_init__(self) -> None:
        validate_identifier(self.host, field="host")
        if self.persona is not None:
            _validate_persona(self.persona)


@dataclass(frozen=True)
class HubDisplay:
    """How the sender wants to be shown (self-declared; not used for routing or auth)."""

    name: str | None = None
    icon_url: str | None = None

    def __post_init__(self) -> None:
        if self.name is not None and (
            not isinstance(self.name, str)
            or not self.name.strip()
            or len(self.name) > _DISPLAY_NAME_MAX
            or any(ch in self.name for ch in "\r\n")
        ):
            raise HubMessageError(
                f"invalid display name: {self.name!r}",
                hint="name must be a non-blank string of at most 80 characters with no line breaks",
            )
        if self.icon_url is not None and (
            not isinstance(self.icon_url, str)
            or len(self.icon_url) > _ICON_URL_MAX
            or not self.icon_url.startswith(("https://", "http://"))
            or any(ch.isspace() for ch in self.icon_url)
        ):
            raise HubMessageError(
                f"invalid display icon_url: {self.icon_url!r}",
                hint="icon_url must start with http:// or https://, be at most 2048 characters and contain no whitespace",
            )

    def to_mapping(self) -> dict[str, str]:
        out: dict[str, str] = {}
        if self.name is not None:
            out["name"] = self.name
        if self.icon_url is not None:
            out["icon_url"] = self.icon_url
        return out

    @classmethod
    def from_mapping(cls, data: Any) -> HubDisplay | None:
        if data is None:
            return None
        if not isinstance(data, Mapping) or set(data) - _DISPLAY_KEYS:
            raise HubMessageError(
                f"invalid display mapping: {data!r}",
                hint="display must be a mapping with only the keys icon_url and name",
            )
        if not data:
            return None
        return cls(name=data.get("name"), icon_url=data.get("icon_url"))


@dataclass(frozen=True)
class HubMessage:
    id: str
    ts: str | None
    room: str
    thread: str | None
    sender: HubAddress
    to: HubAddress | None
    text: str
    attachments: tuple[Attachment, ...]
    hop: int
    origin_id: str | None
    kind: Literal["message", "status", "update"]
    status: str | None
    display: HubDisplay | None = None

    def __post_init__(self) -> None:
        if self.kind not in _HUB_KINDS:
            raise HubMessageError(f"unknown kind: {self.kind!r}", hint=_KIND_HINT)
        if self.status is not None and self.status not in _STATUS_VALUES:
            raise HubMessageError(f"invalid status: {self.status!r}", hint=_STATUS_HINT)

    @classmethod
    def _received(cls, status: str | None, **fields: Any) -> HubMessage:
        """Build a message from a received row or post body.

        Every field is checked as in direct construction except ``status``: an
        unknown status string from a newer peer is kept as is, so the row is not dropped.
        """
        msg = cls(status=None, **fields)
        object.__setattr__(msg, "status", status)
        return msg

    def to_row(self) -> dict[str, Any]:
        validate_identifier(self.room, field="room")
        if self.hop < 0:
            raise HubMessageError(f"invalid hop: {self.hop}", hint="hop must be a non-negative integer")
        row: dict[str, Any] = {
            "message_id": self.id,
            "author": format_author(self.sender),
            "text": self.text,
            "thread_ts": self.thread,
            "kind": self.kind,
            "status": self.status,
            "room": self.room,
            "sender": _address_to_mapping(self.sender),
            "hop": self.hop,
        }
        if self.ts is not None:
            row["ts"] = self.ts
        if self.to is not None:
            row["to"] = _address_to_mapping(self.to)
        if self.origin_id is not None:
            row["origin_id"] = self.origin_id
        if self.display is not None and self.display.to_mapping():
            row["display"] = self.display.to_mapping()
        if self.attachments:
            row["files"] = [_attachment_to_mapping(att) for att in self.attachments]
        return row

    def to_post_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "id": self.id,
            "room": self.room,
            "sender": {"host": self.sender.host},
            "text": self.text,
            "hop": self.hop,
            "kind": self.kind,
        }
        if self.sender.persona is not None:
            body["sender"]["persona"] = self.sender.persona
        if self.thread is not None:
            body["thread"] = self.thread
        if self.to is not None:
            body["to"] = _address_to_mapping(self.to)
        if self.origin_id is not None:
            body["origin_id"] = self.origin_id
        if self.attachments:
            body["attachments"] = [_attachment_to_mapping(att) for att in self.attachments]
        if self.display is not None and self.display.to_mapping():
            body["display"] = self.display.to_mapping()
        return body

    @classmethod
    def from_post_body(cls, body: Mapping[str, Any], *, room: str) -> HubMessage:
        extra = set(body.keys()) - _POST_BODY_KEYS
        if extra:
            raise HubMessageError(
                f"unexpected fields: {sorted(extra)!r}", hint="allowed keys: " + ", ".join(sorted(_POST_BODY_KEYS))
            )
        message_id = body.get("id")
        if not isinstance(message_id, str) or not message_id:
            raise HubMessageError(
                "id is required",
                hint="required fields: id, sender, text; text must be a string and, for kind message, not empty",
            )
        if body.get("room") != room:
            raise HubMessageError("room mismatch", hint="room in the body must equal the room in the path")
        sender = _address_from_post_body(body.get("sender"), field="sender")
        if sender is None:
            raise HubMessageError(
                "sender is required",
                hint="required fields: id, sender, text; text must be a string and, for kind message, not empty",
            )
        kind = body.get("kind", "message")
        if kind not in _HUB_KINDS:
            raise HubMessageError("invalid kind", hint=_KIND_HINT)
        text = body.get("text")
        if not isinstance(text, str):
            raise HubMessageError(
                "text must be a string",
                hint="required fields: id, sender, text; text must be a string and, for kind message, not empty",
            )
        if kind == "message" and not text:
            raise HubMessageError(
                "text must not be empty",
                hint="required fields: id, sender, text; text must be a string and, for kind message, not empty",
            )
        hop = body.get("hop", 0)
        if not isinstance(hop, int) or hop < 0:
            raise HubMessageError("invalid hop", hint="hop must be a non-negative integer")
        thread = body.get("thread")
        if thread is not None and not isinstance(thread, str):
            raise HubMessageError("invalid thread", hint="thread must be a string")
        status = body.get("status")
        if status is not None and not isinstance(status, str):
            raise HubMessageError("invalid status", hint=_STATUS_HINT)
        origin_id = body.get("origin_id")
        if origin_id is not None and not isinstance(origin_id, str):
            raise HubMessageError("invalid origin_id", hint="origin_id must be a string")
        return cls._received(
            status,
            id=message_id,
            ts=None,
            room=room,
            thread=thread,
            sender=sender,
            to=_address_from_post_body(body.get("to"), field="to"),
            text=text,
            attachments=_attachments_from_post_body(body.get("attachments")),
            hop=hop,
            origin_id=origin_id,
            kind=kind,
            display=HubDisplay.from_mapping(body.get("display")),
        )

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> HubMessage:
        kind = row.get("kind")
        if kind not in _HUB_KINDS:
            raise HubMessageError(f"unknown kind: {kind!r}", hint=_KIND_HINT)
        room = row.get("room")
        if not isinstance(room, str):
            raise HubMessageError(f"invalid room: {room!r}", hint="room must be a string matching the identifier rules")
        validate_identifier(room, field="room")
        hop = row.get("hop", 0)
        if not isinstance(hop, int) or hop < 0:
            raise HubMessageError(f"invalid hop: {hop!r}", hint="hop must be a non-negative integer")
        message_id = row.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            raise HubMessageError(f"invalid message_id: {message_id!r}", hint="message_id must be a non-empty string")
        text = row.get("text")
        if not isinstance(text, str):
            raise HubMessageError(f"invalid text: {text!r}", hint="text must be a string")
        thread = row.get("thread_ts")
        if thread is not None and not isinstance(thread, str):
            raise HubMessageError(f"invalid thread_ts: {thread!r}", hint="thread_ts must be a string")
        ts = row.get("ts")
        if ts is not None and not isinstance(ts, str):
            raise HubMessageError(f"invalid ts: {ts!r}", hint="ts must be a string")
        status = row.get("status")
        if status is not None and not isinstance(status, str):
            raise HubMessageError(f"invalid status: {status!r}", hint=_STATUS_HINT)
        sender_data = row.get("sender")
        if sender_data is not None:
            sender = _mapping_to_address(sender_data)
            if sender is None:
                raise HubMessageError("invalid sender", hint=_ADDRESS_HINT)
        else:
            author = row.get("author")
            if not isinstance(author, str):
                raise HubMessageError(f"invalid author: {author!r}", hint=_AUTHOR_HINT)
            sender = parse_author(author)
        to = _mapping_to_address(row.get("to"))
        origin_id = row.get("origin_id")
        if origin_id is not None and not isinstance(origin_id, str):
            raise HubMessageError(f"invalid origin_id: {origin_id!r}", hint="origin_id must be a string")
        attachments: tuple[Attachment, ...] = ()
        files = row.get("files")
        if files:
            if not isinstance(files, list):
                raise HubMessageError("invalid files", hint=_ATTACHMENT_HINT)
            parsed: list[Attachment] = []
            for item in files:
                if not isinstance(item, dict):
                    raise HubMessageError("invalid files", hint=_ATTACHMENT_HINT)
                name = item.get("name")
                if not isinstance(name, str):
                    raise HubMessageError("invalid files", hint=_ATTACHMENT_HINT)
                parsed.append(
                    Attachment(
                        name=name,
                        content_type=item.get("content_type"),
                        uri=item.get("uri"),
                    )
                )
            attachments = tuple(parsed)
        return cls._received(
            status,
            id=message_id,
            ts=ts,
            room=room,
            thread=thread,
            sender=sender,
            to=to,
            text=text,
            attachments=attachments,
            hop=hop,
            origin_id=origin_id,
            kind=kind,
            display=HubDisplay.from_mapping(row.get("display")),
        )


@dataclass(frozen=True)
class HubRevision:
    kind: Literal["update", "status"]
    text: str | None = None
    status: Status | None = None

    def __post_init__(self) -> None:
        if self.kind not in _REVISION_KINDS:
            raise HubMessageError(
                f"unknown kind: {self.kind!r}",
                hint="kind must be one of " + ", ".join(sorted(_REVISION_KINDS)),
            )
        if self.status is not None and not (
            isinstance(self.status, Status) or (isinstance(self.status, str) and self.status in _STATUS_VALUES)
        ):
            raise HubMessageError(f"invalid status: {self.status!r}", hint=_STATUS_HINT)

    def to_patch_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {"kind": self.kind}
        if self.kind == "update":
            if self.text is None:
                raise HubMessageError("text is required for update", hint="an update revision needs a non-empty text")
            body["text"] = self.text
        else:
            if self.status is None:
                raise HubMessageError("status is required", hint="status is required for a status revision")
            try:
                body["status"] = Status(self.status).value
            except (TypeError, ValueError) as exc:
                raise HubMessageError("invalid status", hint=_STATUS_HINT) from exc
        return body

    @classmethod
    def from_patch_body(cls, body: Mapping[str, Any]) -> HubRevision:
        extra = set(body.keys()) - _PATCH_BODY_KEYS
        if extra:
            raise HubMessageError(
                f"unexpected fields: {sorted(extra)!r}", hint="allowed keys: " + ", ".join(sorted(_PATCH_BODY_KEYS))
            )
        kind = body.get("kind")
        if kind not in ("update", "status"):
            raise HubMessageError("kind must be update or status", hint="kind must be update or status")
        if kind == "update":
            text = body.get("text")
            if not isinstance(text, str) or not text:
                raise HubMessageError("text is required for update", hint="an update revision needs a non-empty text")
            return cls(kind="update", text=text)
        status_val = body.get("status")
        if status_val is None:
            raise HubMessageError("status is required", hint="status is required for a status revision")
        try:
            status = Status(status_val)
        except (TypeError, ValueError) as exc:
            raise HubMessageError("invalid status", hint=_STATUS_HINT) from exc
        return cls(kind="status", status=status)


@runtime_checkable
class HubTransport(Protocol):
    def send(self, message: HubMessage) -> str | None: ...

    def revise(
        self,
        room: str,
        message_id: str,
        *,
        kind: Literal["update", "status"],
        text: str | None = None,
        status: Status | None = None,
    ) -> bool: ...

    def poll(
        self,
        room: str,
        after: str | None,
        *,
        limit: int = 100,
    ) -> tuple[list[HubMessage], str | None] | None: ...

    def guard_context(
        self,
        room: str,
        thread: str | None,
    ) -> tuple[list[Mapping[str, Any]], int] | None: ...
