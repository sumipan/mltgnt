"""Download image files attached to a Slack event and store them locally.

Layout: ``<dest_root>/<channel>/<YYYY-MM-DD>/<file id>_<name><ext>`` (date in ``tz``).
"""

from __future__ import annotations

import logging
import re
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "SavedMedia",
    "SaveImagesResult",
    "SkippedMedia",
    "ext_from_mimetype",
    "safe_filename",
    "save_images",
]

_log = logging.getLogger(__name__)

_STEM_MAX = 80
_UNSAFE_CHARS_RE = re.compile(r"[/\\:*?\"<>|\x00-\x1f]")
_EXT_BY_MIMETYPE = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/heic": ".heic",
    "image/heif": ".heif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
}
_THUMB_URL_KEYS = (
    "thumb_1024",
    "thumb_960",
    "thumb_800",
    "thumb_720",
    "thumb_480",
    "thumb_360",
)
_MIMETYPE_BY_EXT: dict[str, str] = {}
for _mime, _ext in _EXT_BY_MIMETYPE.items():
    if _ext == ".jpg":
        _MIMETYPE_BY_EXT[_ext] = "image/jpeg"
    elif _ext not in _MIMETYPE_BY_EXT:
        _MIMETYPE_BY_EXT[_ext] = _mime

Fetch = Callable[[str, Mapping[str, str]], bytes]


@dataclass(frozen=True)
class SavedMedia:
    path: Path
    file_id: str
    mimetype: str
    original_name: str | None
    downscaled: bool


SkippedReason = Literal["oversized", "no_url", "download_failed", "write_failed"]


@dataclass(frozen=True)
class SkippedMedia:
    file_id: str
    original_name: str | None
    mimetype: str
    size: int
    reason: SkippedReason


@dataclass(frozen=True)
class SaveImagesResult:
    saved: tuple[SavedMedia, ...]
    skipped: tuple[SkippedMedia, ...]


def _skipped_media(f: Mapping[str, Any], reason: SkippedReason) -> SkippedMedia:
    return SkippedMedia(
        file_id=str(f.get("id") or "UNKNOWN"),
        original_name=f.get("name") or None,
        mimetype=str(f.get("mimetype") or ""),
        size=int(f.get("size") or 0),
        reason=reason,
    )


def _download_url_for_file(
    f: Mapping[str, Any],
    *,
    file_id: str,
    size: int,
    max_bytes: int,
    log: logging.Logger,
) -> tuple[str | None, bool]:
    """Return ``(url, used_thumbnail)``; log and return ``(None, False)`` when nothing to fetch."""
    if size <= max_bytes:
        url = f.get("url_private_download") or f.get("url_private")
        if not url:
            log.warning("media_store: no download URL for file id=%s", file_id)
            return None, False
        return str(url), False

    for key in _THUMB_URL_KEYS:
        thumb_url = f.get(key)
        if thumb_url:
            log.info("media_store: oversized file id=%s size=%d; using %s", file_id, size, key)
            return str(thumb_url), True
    log.warning(
        "media_store: skip oversized file id=%s size=%d (max=%d); no thumbnail",
        file_id,
        size,
        max_bytes,
    )
    return None, False


def _ext_and_mimetype_from_thumb_url(url: str) -> tuple[str | None, str | None]:
    path = urllib.parse.urlsplit(url).path
    ext = Path(path).suffix.lower()
    if not ext or ext not in _MIMETYPE_BY_EXT:
        return None, None
    return ext, _MIMETYPE_BY_EXT[ext]


def _urllib_fetch(url: str, headers: Mapping[str, str]) -> bytes:
    request = urllib.request.Request(url, headers=dict(headers))
    with urllib.request.urlopen(request, timeout=30) as resp:  # noqa: S310 - URL comes from Slack file metadata
        data: bytes = resp.read()
    return data


def save_images(
    event: Mapping[str, Any],
    *,
    dest_root: Path,
    tz: tzinfo,
    token: str | None = None,
    fetch: Fetch | None = None,
    logger: logging.Logger | None = None,
    max_bytes: int = 20_971_520,
) -> SaveImagesResult:
    """Save the ``image/*`` entries of ``event["files"]``; classify each as saved or skipped.

    Non-images are omitted from both ``saved`` and ``skipped``. ``fetch(url, headers)``
    defaults to urllib.
    """
    log = logger or _log
    files = event.get("files")
    if not files:
        return SaveImagesResult(saved=(), skipped=())
    get = fetch or _urllib_fetch
    dest_dir = _dest_dir_for_event(event, dest_root, tz)
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    saved: list[SavedMedia] = []
    skipped: list[SkippedMedia] = []
    for f in files:
        file_id = str(f.get("id") or "UNKNOWN")
        mimetype = str(f.get("mimetype") or "")
        if not mimetype.startswith("image/"):
            log.info("media_store: skip non-image file id=%s mimetype=%s", file_id, mimetype)
            continue
        size = int(f.get("size") or 0)
        url, used_thumbnail = _download_url_for_file(
            f, file_id=file_id, size=size, max_bytes=max_bytes, log=log
        )
        if not url:
            reason: SkippedReason = "oversized" if size > max_bytes else "no_url"
            skipped.append(_skipped_media(f, reason))
            continue
        try:
            data = get(url, headers)
        except Exception as exc:
            log.error("media_store: download failed id=%s: %s", file_id, exc)
            skipped.append(_skipped_media(f, "download_failed"))
            continue
        if len(data) > max_bytes:
            log.warning(
                "media_store: skip downloaded data over limit id=%s len=%d (max=%d)",
                file_id,
                len(data),
                max_bytes,
            )
            skipped.append(_skipped_media(f, "oversized"))
            continue

        save_mimetype = mimetype
        save_ext = ext_from_mimetype(mimetype)
        if used_thumbnail:
            thumb_ext, thumb_mime = _ext_and_mimetype_from_thumb_url(url)
            if thumb_ext is not None and thumb_mime is not None:
                save_ext = thumb_ext
                save_mimetype = thumb_mime

        original_name = f.get("name") or None
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            path = dest_dir / safe_filename(file_id, original_name, save_ext, dest_dir)
            path.write_bytes(data)
        except OSError as exc:
            log.error("media_store: write failed id=%s dir=%s: %s", file_id, dest_dir, exc)
            skipped.append(_skipped_media(f, "write_failed"))
            continue
        saved.append(
            SavedMedia(
                path=path,
                file_id=file_id,
                mimetype=save_mimetype,
                original_name=original_name,
                downscaled=used_thumbnail,
            )
        )
        log.info("media_store: saved id=%s -> %s", file_id, path)
    return SaveImagesResult(saved=tuple(saved), skipped=tuple(skipped))


def _dest_dir_for_event(event: Mapping[str, Any], dest_root: Path, tz: tzinfo) -> Path:
    channel = str(event.get("channel") or "UNKNOWN")
    try:
        epoch = float(str(event.get("ts", "0")).split(".")[0])
    except ValueError:
        epoch = 0.0
    return dest_root / channel / datetime.fromtimestamp(epoch, tz=tz).strftime("%Y-%m-%d")


def safe_filename(file_id: str, name: str | None, ext: str, dest_dir: Path) -> str:
    """OS-safe ``<file id>_<stem><ext>``; ``_<n>`` is appended on collision."""
    if name:
        stem = _UNSAFE_CHARS_RE.sub("", Path(name).stem).replace("..", "").lstrip(".")
        base = f"{file_id}_{stem[:_STEM_MAX] or file_id}"
    else:
        base = file_id
    candidate = f"{base}{ext}"
    n = 1
    while (dest_dir / candidate).exists():
        candidate = f"{base}_{n}{ext}"
        n += 1
    return candidate


def ext_from_mimetype(mimetype: str) -> str:
    """``image/png`` -> ``.png``; unknown subtypes map to ``.<subtype>`` (``.bin`` if empty)."""
    ext = _EXT_BY_MIMETYPE.get(mimetype)
    if ext:
        return ext
    sub = mimetype.split("/", 1)[-1].split(";")[0].strip()
    return f".{sub}" if sub else ".bin"
