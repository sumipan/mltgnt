"""FastAPI app of the WebChat medium. FastAPI / uvicorn are imported lazily.

Endpoints: ``GET /`` (redirects to the default channel), channel pages under ``/c/{slug}``,
``GET /config``, ``GET /api/channels``, ``GET /api/c/{slug}/messages`` (``?day=`` or
``?limit=[&before=<ts>]``), ``POST /api/c/{slug}/messages``, ``GET /api/c/{slug}/threads/{id}``,
``POST /api/c/{slug}/messages/{id}/bookmark``, ``POST /api/c/{slug}/messages/{id}/reactions``,
``GET /api/c/{slug}/bookmarks``,
``GET /api/c/{slug}/stream`` (SSE), ``GET /activity``, ``GET /api/activity``, ``POST /files?name=``,
``GET /files/{day}/{name}``,
``GET /assets/{name}``, push and PWA routes. SSE event ids are ``<day>:<byte offset>``.
"""

import asyncio
import json
import logging
import mimetypes
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from mltgnt.interfaces import id_map
from mltgnt.media._core.types import MediaEvent, MediaReaction
from mltgnt.media.webchat.config import ResolvedWebChatChannel, WebChatMediaConfig
from mltgnt.media.webchat.files import WebChatFiles
from mltgnt.media.webchat.inbound import DEFAULT_AUTHOR, file_entries, to_media_event
from mltgnt.media.webchat.pwa import manifest as pwa_manifest
from mltgnt.media.webchat.pwa import resolve_pwa_icon, service_worker_source
from mltgnt.media.webchat.push import PushSubscriptionStore, PushWorker, push_enabled, validate_delete_body, validate_subscription
from mltgnt.media.webchat.store import WebChatStore
from mltgnt.media.webchat.ui import INDEX_HTML

__all__ = ["EventHandler", "create_app", "serve"]

_log = logging.getLogger(__name__)

_EXTRA_HINT = "fastapi is not installed; install the extra: pip install 'mltgnt[webchat]'"
_SSE_KINDS = frozenset({"message", "update", "status", "bookmark", "reaction"})
_ACTIVITY_KINDS = frozenset({"message", "update", "status"})
_ACTIVITY_TEXT_CAP = 120


class EventHandler(Protocol):
    """What the app needs from ``MediaBridge``."""

    def handle_event(self, event: MediaEvent) -> Any: ...


def parse_event_id(value: str | None) -> tuple[date, int] | None:
    """``<YYYY-MM-DD>:<offset>`` -> ``(day, offset)``; None when missing or malformed."""
    if not value:
        return None
    day_text, sep, offset_text = value.partition(":")
    if not sep:
        return None
    try:
        day = date.fromisoformat(day_text)
        offset = int(offset_text)
    except ValueError:
        return None
    if offset < 0:
        return None
    return day, offset


def safe_asset_path(assets_dir: Path, name: str) -> Path | None:
    """Return a regular file directly under ``assets_dir``, or None when unsafe."""
    if not name or "/" in name or "\\" in name or name in (".", "..") or ".." in name:
        return None
    base = assets_dir.resolve()
    candidate = (assets_dir / name).resolve()
    if candidate.parent != base or not candidate.is_file():
        return None
    return candidate


def _sse(row: dict[str, Any], event_id: str) -> str:
    kind = row.get("kind") if row.get("kind") in _SSE_KINDS else "message"
    return f"id: {event_id}\nevent: {kind}\ndata: {json.dumps(row, ensure_ascii=False)}\n\n"


def _activity_rows(slug: str, channel_name: str, store: WebChatStore) -> list[dict[str, Any]]:
    """Agent posts in one channel; first ``message`` row sets metadata, latest content row sets text."""
    first_message: dict[str, dict[str, Any]] = {}
    latest_content: dict[str, dict[str, Any]] = {}
    for day in store.days():
        raw_rows, _ = store.read_from(day)
        for _end, row in raw_rows:
            message_id = row.get("message_id")
            if not isinstance(message_id, str) or not message_id:
                continue
            kind = row.get("kind")
            if kind == "message" and message_id not in first_message:
                first_message[message_id] = row
            if kind in _ACTIVITY_KINDS:
                latest_content[message_id] = row
    out: list[dict[str, Any]] = []
    for message_id, first in first_message.items():
        if first.get("author") == DEFAULT_AUTHOR:
            continue
        latest = latest_content.get(message_id, first)
        text = str(latest.get("text") or "")
        if len(text) > _ACTIVITY_TEXT_CAP:
            text = text[:_ACTIVITY_TEXT_CAP]
        entry: dict[str, Any] = {
            "slug": slug,
            "channel_name": channel_name,
            "message_id": message_id,
            "thread_ts": first.get("thread_ts"),
            "author": first.get("author"),
            "text": text,
            "ts": first.get("ts"),
        }
        display = latest.get("display")
        if isinstance(display, dict):
            entry["display"] = display
        out.append(entry)
    return out


def _channel_last_ts(store: WebChatStore) -> str | None:
    days = store.days()
    if not days:
        return None
    day = max(days)
    rows = store.read(day)
    if not rows:
        return None
    ts = rows[-1].get("ts")
    return str(ts) if ts is not None else None


def _run_event(bridge: EventHandler, event: MediaEvent) -> None:
    try:
        bridge.handle_event(event)
    except Exception:
        _log.exception("[webchat] handle_event failed message_id=%s", event.message_id)


def _run_reaction(bridge: EventHandler, reaction: MediaReaction) -> None:
    handler = getattr(bridge, "handle_reaction", None)
    if handler is None:
        return
    try:
        handler(reaction)
    except Exception:
        _log.exception("[webchat] handle_reaction failed message_id=%s", reaction.message_id)


def create_app(
    config: WebChatMediaConfig,
    bridge: EventHandler,
    *,
    store: WebChatStore | None = None,
    files: WebChatFiles | None = None,
    poll_interval_sec: float = 0.5,
    stream_timeout_sec: float | None = None,
    push_worker: PushWorker | None = None,
    push_store: PushSubscriptionStore | None = None,
) -> Any:
    """Build the FastAPI app. ``POST /api/c/{slug}/messages`` stores the message, then runs the turn.

    ``stream_timeout_sec`` closes ``GET /api/c/{slug}/stream`` after that many seconds (the browser
    reconnects with ``Last-Event-ID``); None keeps it open until the client leaves.
    """
    try:
        from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
        from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
    except ImportError as exc:
        raise ImportError(_EXTRA_HINT) from exc

    resolved = config.resolved_channels
    default_slug = resolved[0].slug
    stores: dict[str, WebChatStore] = {ch.slug: WebChatStore(ch.store_dir) for ch in resolved}
    if store is not None:
        stores[default_slug] = store
    files = files if files is not None else WebChatFiles(config.resolved_files_dir, max_bytes=config.max_upload_bytes)
    push_active = push_enabled(config)
    subscription_store = push_store if push_store is not None else PushSubscriptionStore(config.store_dir)
    worker = push_worker if push_active else None
    if worker is None and push_active:
        worker = PushWorker(
            [(ch.slug, stores[ch.slug]) for ch in resolved],
            subscription_store,
            config.push,
            display_names=config.display_names,
            stop_event=threading.Event(),
            poll_interval_sec=poll_interval_sec,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if worker is not None:
            worker.start()
        yield
        if worker is not None:
            worker.stop()

    app = FastAPI(title="mltgnt webchat", lifespan=lifespan)

    def _require_channel(slug: str) -> tuple[ResolvedWebChatChannel, WebChatStore]:
        ch = config.channel_by_slug(slug)
        if ch is None:
            raise HTTPException(status_code=404, detail="unknown channel")
        return ch, stores[ch.slug]

    def _channel_page(requested_slug: str, tail: str = "") -> Any:
        if config.channel_by_slug(requested_slug) is not None:
            return HTMLResponse(INDEX_HTML)
        return RedirectResponse(f"/c/{default_slug}{tail}", status_code=302)

    @app.get("/")
    def index() -> RedirectResponse:
        return RedirectResponse(f"/c/{default_slug}", status_code=302)

    @app.get("/activity")
    def activity_page() -> HTMLResponse:
        return HTMLResponse(INDEX_HTML)

    @app.get("/api/activity")
    def list_activity(limit: int = 50) -> list[dict[str, Any]]:
        cap = max(0, min(limit, 200))
        rows: list[dict[str, Any]] = []
        for ch in resolved:
            rows.extend(_activity_rows(ch.slug, ch.name, stores[ch.slug]))
        rows.sort(key=lambda row: str(row.get("ts") or ""), reverse=True)
        return rows[:cap]

    @app.get("/c/{requested_slug}")
    def channel_index(requested_slug: str) -> Any:
        return _channel_page(requested_slug)

    @app.get("/c/{requested_slug}/t/{message_id}")
    def channel_thread(requested_slug: str, message_id: str) -> Any:
        return _channel_page(requested_slug, f"/t/{message_id}")

    @app.get("/c/{requested_slug}/p/{message_id}")
    def channel_permalink(requested_slug: str, message_id: str) -> Any:
        return _channel_page(requested_slug, f"/p/{message_id}")

    @app.get("/c/{requested_slug}/bookmarks")
    def channel_bookmarks(requested_slug: str) -> Any:
        return _channel_page(requested_slug, "/bookmarks")

    @app.get("/config")
    def get_config() -> dict[str, Any]:
        return {
            "avatars": dict(config.avatars),
            "display_names": dict(config.display_names),
            "channels": [{"slug": ch.slug, "name": ch.name} for ch in resolved],
            "default_channel": default_slug,
            "max_upload_bytes": files.max_bytes,
            "push_enabled": push_active,
            "header_meters_url": config.header_meters_url,
        }

    @app.get("/api/channels")
    def list_channels() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ch in resolved:
            out.append(
                {
                    "slug": ch.slug,
                    "name": ch.name,
                    "last_ts": _channel_last_ts(stores[ch.slug]),
                }
            )
        return out

    @app.get("/manifest.webmanifest")
    def get_manifest() -> JSONResponse:
        return JSONResponse(pwa_manifest(config), media_type="application/manifest+json")

    @app.get("/sw.js")
    def get_service_worker() -> PlainTextResponse:
        return PlainTextResponse(
            service_worker_source(),
            media_type="application/javascript",
            headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
        )

    def _pwa_icon(size: Literal[192, 512]) -> Any:
        path = resolve_pwa_icon(config, size)
        if path is None:
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="image/png")

    @app.get("/pwa/icon-192.png")
    def get_pwa_icon_192() -> Any:
        return _pwa_icon(192)

    @app.get("/pwa/icon-512.png")
    def get_pwa_icon_512() -> Any:
        return _pwa_icon(512)

    if push_active:

        @app.get("/push/vapid-public-key")
        def get_vapid_public_key() -> dict[str, str]:
            key = config.push.vapid_public_key
            if not key:
                raise HTTPException(status_code=404)
            return {"public_key": key}

        @app.post("/push/subscriptions", status_code=204)
        async def upsert_push_subscription(request: Request) -> Response:
            try:
                body = await request.json()
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="body must be JSON") from exc
            if not isinstance(body, dict):
                raise HTTPException(status_code=422, detail="body must be a JSON object")
            try:
                validate_subscription(body)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                subscription_store.upsert(body)
            except OSError as exc:
                _log.error("[webchat] push subscription upsert failed: %s", exc)
                raise HTTPException(status_code=503, detail="store unavailable") from exc
            return Response(status_code=204)

        @app.delete("/push/subscriptions", status_code=204)
        async def delete_push_subscription(request: Request) -> Response:
            try:
                body = await request.json()
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="body must be JSON") from exc
            if not isinstance(body, dict):
                raise HTTPException(status_code=422, detail="body must be a JSON object")
            try:
                endpoint = validate_delete_body(body)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                subscription_store.delete(endpoint)
            except OSError as exc:
                _log.error("[webchat] push subscription delete failed: %s", exc)
                raise HTTPException(status_code=503, detail="store unavailable") from exc
            return Response(status_code=204)

    @app.get("/assets/{name}")
    def get_asset(name: str) -> Any:
        if config.assets_dir is None:
            raise HTTPException(status_code=404)
        path = safe_asset_path(config.assets_dir, name)
        if path is None:
            raise HTTPException(status_code=404)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type)

    @app.get("/api/c/{slug}/messages")
    def list_messages(
        slug: str,
        day: date | None = None,
        limit: int | None = None,
        before: str | None = None,
    ) -> list[dict[str, Any]]:
        _ch, channel_store = _require_channel(slug)
        if day is None and limit is not None:
            cutoff = None
            if before:
                try:
                    cutoff = datetime.fromisoformat(before.replace(" ", "+"))
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail="before must be an ISO timestamp") from exc
            return channel_store.recent(max(0, min(limit, 1000)), before=cutoff)
        return channel_store.read(day or channel_store.today())

    @app.post("/files", status_code=201)
    async def upload_file(request: Request, name: str | None = None) -> dict[str, Any]:
        length = request.headers.get("content-length")
        if length is not None and length.isdigit() and int(length) > files.max_bytes:
            raise HTTPException(status_code=413, detail="file too large")
        data = await request.body()
        try:
            return files.save(data, content_type=request.headers.get("content-type", ""), name=name)
        except ValueError as exc:
            status = 413 if len(data) > files.max_bytes else 415 if data else 422
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        except OSError as exc:
            _log.error("[webchat] file save failed: %s", exc)
            raise HTTPException(status_code=503, detail="store unavailable") from exc

    @app.get("/files/{day}/{name}")
    def get_file(day: str, name: str) -> Any:
        path = files.path(f"{day}/{name}")
        if path is None:
            raise HTTPException(status_code=404)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/c/{slug}/bookmarks")
    def list_bookmarks(slug: str) -> list[dict[str, Any]]:
        _ch, channel_store = _require_channel(slug)
        return channel_store.bookmarks()

    @app.post("/api/c/{slug}/messages", status_code=202)
    async def post_message(slug: str, request: Request, background: BackgroundTasks) -> dict[str, Any]:
        ch, channel_store = _require_channel(slug)
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="body must be JSON") from exc
        message_id = uuid.uuid4().hex
        try:
            event = to_media_event(body, space_id=ch.space_id, message_id=message_id, files=files)
            entries = file_entries(body, files)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        thread = id_map.resolve(event.conversation_id)[1]
        thread_ts = None if thread == message_id else thread
        try:
            channel_store.append(
                message_id=message_id, author=event.author, text=event.text, thread_ts=thread_ts, files=entries
            )
        except OSError as exc:
            _log.error("[webchat] store append failed: %s", exc)
            raise HTTPException(status_code=503, detail="store unavailable") from exc
        background.add_task(_run_event, bridge, event)
        return {"message_id": message_id, "thread_ts": thread_ts, "conversation_id": event.conversation_id}

    @app.post("/api/c/{slug}/messages/{message_id}/bookmark")
    async def set_bookmark(slug: str, message_id: str, request: Request) -> dict[str, Any]:
        _ch, channel_store = _require_channel(slug)
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="body must be JSON") from exc
        if not isinstance(body, dict) or set(body.keys()) != {"bookmarked"}:
            raise HTTPException(status_code=422, detail="body must be {\"bookmarked\": bool}")
        bookmarked = body["bookmarked"]
        if not isinstance(bookmarked, bool):
            raise HTTPException(status_code=422, detail="bookmarked must be a bool")
        try:
            row = channel_store.set_bookmark(message_id, bookmarked)
        except OSError as exc:
            _log.error("[webchat] bookmark failed: %s", exc)
            raise HTTPException(status_code=503, detail="store unavailable") from exc
        if row is None:
            raise HTTPException(status_code=404, detail="unknown or non-root message_id")
        return channel_store.enrich(channel_store.latest(message_id) or row)

    @app.post("/api/c/{slug}/messages/{message_id}/reactions")
    async def post_reaction(
        slug: str,
        message_id: str,
        request: Request,
        background: BackgroundTasks,
    ) -> dict[str, Any]:
        ch, channel_store = _require_channel(slug)
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="body must be JSON") from exc
        if not isinstance(body, dict) or set(body.keys()) != {"name"}:
            raise HTTPException(status_code=422, detail='body must be {"name": "<reaction>"}')
        name = body["name"]
        if not isinstance(name, str) or not name:
            raise HTTPException(status_code=422, detail="name must be a non-empty string")
        try:
            row = channel_store.add_reaction(message_id, name, reacted_by=DEFAULT_AUTHOR)
        except OSError as exc:
            _log.error("[webchat] reaction failed: %s", exc)
            raise HTTPException(status_code=503, detail="store unavailable") from exc
        if row is None:
            raise HTTPException(status_code=404, detail="unknown message_id")
        reaction = MediaReaction(
            space_id=ch.space_id,
            message_id=id_map.to_message_id(ch.space_id, message_id),
            name=name,
            author=DEFAULT_AUTHOR,
            raw=dict(body),
        )
        background.add_task(_run_reaction, bridge, reaction)
        return channel_store.enrich(channel_store.latest(message_id) or row)

    @app.get("/api/c/{slug}/threads/{thread_id}")
    def get_thread(slug: str, thread_id: str) -> list[dict[str, Any]]:
        _ch, channel_store = _require_channel(slug)
        return channel_store.thread(thread_id)

    @app.get("/api/c/{slug}/stream")
    def stream(slug: str, request: Request) -> Any:
        _ch, channel_store = _require_channel(slug)
        resume = parse_event_id(request.headers.get("last-event-id"))
        if resume is None:
            today = channel_store.today()
            path = channel_store.path_for(today)
            resume = (today, path.stat().st_size if path.is_file() else 0)
        return StreamingResponse(
            _tail(request, channel_store, resume, poll_interval_sec, stream_timeout_sec),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    return app


async def _tail(
    request: Any,
    store: WebChatStore,
    start: tuple[date, int],
    poll_interval_sec: float,
    timeout_sec: float | None,
    *,
    monotonic: Callable[[], float] = time.monotonic,
) -> AsyncIterator[str]:
    """Yield SSE frames for rows appended after ``start``, following the day file across midnight."""
    day, offset = start
    deadline = None if timeout_sec is None else monotonic() + timeout_sec
    yield "retry: 1000\n\n"
    while True:
        # Decide before reading: rows written after this read must not be left behind.
        next_day = store.next_day(day)
        rows, offset = store.read_from(day, offset)
        for end, row in rows:
            yield _sse(store.enrich(row), f"{day.isoformat()}:{end}")
        if next_day is not None:
            day, offset = next_day, 0
            continue
        if deadline is not None and monotonic() >= deadline:
            return
        if await request.is_disconnected():
            return
        await asyncio.sleep(poll_interval_sec)


def serve(
    app: Any,
    config: WebChatMediaConfig,
    *,
    runner: Callable[..., Any] | None = None,
) -> None:
    """Run ``app`` on ``config.host:config.port`` (blocking). ``runner`` replaces ``uvicorn.run``."""
    if runner is None:
        try:
            import uvicorn
        except ImportError as exc:
            raise ImportError("uvicorn is not installed; install the extra: pip install 'mltgnt[webchat]'") from exc
        runner = uvicorn.run
    runner(app, host=config.host, port=config.port)
