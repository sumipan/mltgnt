"""Hub envelope types and transport boundary (no media-layer imports)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from mltgnt.interfaces.media import Status
from mltgnt.interfaces.turn import Attachment

__all__ = [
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


def validate_identifier(value: str, *, field: str) -> str:
    if not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(f"invalid {field}: {value!r}")
    if ".." in value:
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def _validate_persona(value: str) -> str:
    if not value or len(value) > 64:
        raise ValueError(f"invalid persona: {value!r}")
    if "/" in value or ":" in value or any(ord(c) < 32 for c in value):
        raise ValueError(f"invalid persona: {value!r}")
    if "[" in value or "]" in value:
        raise ValueError(f"invalid persona: {value!r}")
    if value == HUMAN_PERSONA_AUTHOR:
        raise ValueError(f"invalid persona: {value!r}")
    return value


def format_author(address: HubAddress) -> str:
    if address.persona is not None:
        return f"{address.host}/{address.persona}"
    return f"{address.host}/{HUMAN_PERSONA_AUTHOR}"


def parse_author(author: str) -> HubAddress:
    if "/" not in author:
        raise ValueError(f"invalid author: {author!r}")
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
        raise ValueError("attachments must be a list")
    out: list[Attachment] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("invalid attachments")
        if set(item) - _ATTACHMENT_KEYS:
            raise ValueError("unexpected attachment fields")
        name = item.get("name")
        if not isinstance(name, str):
            raise ValueError("invalid attachments")
        content_type = item.get("content_type")
        uri = item.get("uri")
        if content_type is not None and not isinstance(content_type, str):
            raise ValueError("invalid attachments")
        if uri is not None and not isinstance(uri, str):
            raise ValueError("invalid attachments")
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
        raise ValueError(f"invalid {field}")
    if set(data) - _ADDRESS_KEYS:
        raise ValueError(f"unexpected {field} fields")
    host = data.get("host")
    if not isinstance(host, str):
        raise ValueError(f"invalid {field}")
    persona = data.get("persona")
    if persona is not None and not isinstance(persona, str):
        raise ValueError(f"invalid {field}")
    return HubAddress(host, persona)


def _mapping_to_address(data: Any) -> HubAddress | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError(f"invalid address mapping: {data!r}")
    host = data.get("host")
    if not isinstance(host, str):
        raise ValueError(f"invalid address mapping: {data!r}")
    persona = data.get("persona")
    if persona is not None and not isinstance(persona, str):
        raise ValueError(f"invalid address mapping: {data!r}")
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
            raise ValueError(f"invalid display name: {self.name!r}")
        if self.icon_url is not None and (
            not isinstance(self.icon_url, str)
            or len(self.icon_url) > _ICON_URL_MAX
            or not self.icon_url.startswith(("https://", "http://"))
            or any(ch.isspace() for ch in self.icon_url)
        ):
            raise ValueError(f"invalid display icon_url: {self.icon_url!r}")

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
            raise ValueError(f"invalid display mapping: {data!r}")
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

    def to_row(self) -> dict[str, Any]:
        validate_identifier(self.room, field="room")
        if self.hop < 0:
            raise ValueError(f"invalid hop: {self.hop}")
        if self.kind not in _HUB_KINDS:
            raise ValueError(f"unknown kind: {self.kind!r}")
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
            raise ValueError(f"unexpected fields: {sorted(extra)!r}")
        message_id = body.get("id")
        if not isinstance(message_id, str) or not message_id:
            raise ValueError("id is required")
        if body.get("room") != room:
            raise ValueError("room mismatch")
        sender = _address_from_post_body(body.get("sender"), field="sender")
        if sender is None:
            raise ValueError("sender is required")
        kind = body.get("kind", "message")
        if kind not in _HUB_KINDS:
            raise ValueError("invalid kind")
        text = body.get("text")
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        if kind == "message" and not text:
            raise ValueError("text must not be empty")
        hop = body.get("hop", 0)
        if not isinstance(hop, int) or hop < 0:
            raise ValueError("invalid hop")
        thread = body.get("thread")
        if thread is not None and not isinstance(thread, str):
            raise ValueError("invalid thread")
        status = body.get("status")
        if status is not None and not isinstance(status, str):
            raise ValueError("invalid status")
        origin_id = body.get("origin_id")
        if origin_id is not None and not isinstance(origin_id, str):
            raise ValueError("invalid origin_id")
        return cls(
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
            status=status,
            display=HubDisplay.from_mapping(body.get("display")),
        )

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> HubMessage:
        kind = row.get("kind")
        if kind not in _HUB_KINDS:
            raise ValueError(f"unknown kind: {kind!r}")
        room = row.get("room")
        if not isinstance(room, str):
            raise ValueError(f"invalid room: {room!r}")
        validate_identifier(room, field="room")
        hop = row.get("hop", 0)
        if not isinstance(hop, int) or hop < 0:
            raise ValueError(f"invalid hop: {hop!r}")
        message_id = row.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            raise ValueError(f"invalid message_id: {message_id!r}")
        text = row.get("text")
        if not isinstance(text, str):
            raise ValueError(f"invalid text: {text!r}")
        thread = row.get("thread_ts")
        if thread is not None and not isinstance(thread, str):
            raise ValueError(f"invalid thread_ts: {thread!r}")
        ts = row.get("ts")
        if ts is not None and not isinstance(ts, str):
            raise ValueError(f"invalid ts: {ts!r}")
        status = row.get("status")
        if status is not None and not isinstance(status, str):
            raise ValueError(f"invalid status: {status!r}")
        sender_data = row.get("sender")
        if sender_data is not None:
            sender = _mapping_to_address(sender_data)
            if sender is None:
                raise ValueError("invalid sender")
        else:
            author = row.get("author")
            if not isinstance(author, str):
                raise ValueError(f"invalid author: {author!r}")
            sender = parse_author(author)
        to = _mapping_to_address(row.get("to"))
        origin_id = row.get("origin_id")
        if origin_id is not None and not isinstance(origin_id, str):
            raise ValueError(f"invalid origin_id: {origin_id!r}")
        attachments: tuple[Attachment, ...] = ()
        files = row.get("files")
        if files:
            if not isinstance(files, list):
                raise ValueError("invalid files")
            parsed: list[Attachment] = []
            for item in files:
                if not isinstance(item, dict):
                    raise ValueError("invalid files")
                name = item.get("name")
                if not isinstance(name, str):
                    raise ValueError("invalid files")
                parsed.append(
                    Attachment(
                        name=name,
                        content_type=item.get("content_type"),
                        uri=item.get("uri"),
                    )
                )
            attachments = tuple(parsed)
        return cls(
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
            status=status,
            display=HubDisplay.from_mapping(row.get("display")),
        )


@dataclass(frozen=True)
class HubRevision:
    kind: Literal["update", "status"]
    text: str | None = None
    status: Status | None = None

    def to_patch_body(self) -> dict[str, Any]:
        body: dict[str, Any] = {"kind": self.kind}
        if self.kind == "update":
            if self.text is None:
                raise ValueError("text is required for update")
            body["text"] = self.text
        else:
            if self.status is None:
                raise ValueError("status is required")
            try:
                body["status"] = Status(self.status).value
            except (TypeError, ValueError) as exc:
                raise ValueError("invalid status") from exc
        return body

    @classmethod
    def from_patch_body(cls, body: Mapping[str, Any]) -> HubRevision:
        extra = set(body.keys()) - _PATCH_BODY_KEYS
        if extra:
            raise ValueError(f"unexpected fields: {sorted(extra)!r}")
        kind = body.get("kind")
        if kind not in ("update", "status"):
            raise ValueError("kind must be update or status")
        if kind == "update":
            text = body.get("text")
            if not isinstance(text, str) or not text:
                raise ValueError("text is required for update")
            return cls(kind="update", text=text)
        status_val = body.get("status")
        if status_val is None:
            raise ValueError("status is required")
        try:
            status = Status(status_val)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid status") from exc
        return cls(kind="status", status=status)


@runtime_checkable
class HubTransport(Protocol):
    def send(self, message: HubMessage) -> str | None:
        ...

    def revise(
        self,
        room: str,
        message_id: str,
        *,
        kind: Literal["update", "status"],
        text: str | None = None,
        status: Status | None = None,
    ) -> bool:
        ...

    def poll(
        self,
        room: str,
        after: str | None,
        *,
        limit: int = 100,
    ) -> tuple[list[HubMessage], str | None] | None:
        ...

    def guard_context(
        self,
        room: str,
        thread: str | None,
    ) -> tuple[list[Mapping[str, Any]], int] | None:
        ...
