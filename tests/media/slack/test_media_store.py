"""mltgnt.media.slack.media_store (#4029, #8351, #8357)."""

from __future__ import annotations

import logging
from datetime import timedelta, timezone, UTC
from pathlib import Path

import pytest

from mltgnt.media.slack import media_store

# 2024-01-01T23:30:00Z: still Jan 1 in UTC, already Jan 2 at UTC+9.
_TS = "1704151800.000100"


class FakeFetch:
    def __init__(self, data: bytes = b"img", fail: set[str] | None = None) -> None:
        self.data = data
        self.fail = fail or set()
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, url: str, headers: dict[str, str]) -> bytes:
        self.calls.append((url, headers))
        if url in self.fail:
            raise OSError("download failed")
        return self.data


def _file(file_id: str, **kwargs: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": file_id,
        "mimetype": "image/png",
        "size": 3,
        "name": "photo.png",
        "url_private_download": f"https://files.example.test/{file_id}",
    }
    base.update(kwargs)
    return base


def test_saves_under_dest_root_by_channel_and_local_date(tmp_path: Path) -> None:
    fetch = FakeFetch()
    event = {"channel": "C1", "ts": _TS, "files": [_file("F1")]}
    tz = timezone(timedelta(hours=9))
    result = media_store.save_images(event, dest_root=tmp_path, tz=tz, token="xoxb-t", fetch=fetch)
    assert len(result.saved) == 1
    item = result.saved[0]
    assert item.path == tmp_path / "C1" / "2024-01-02" / "F1_photo.png"
    assert item.path.read_bytes() == b"img"
    assert (item.file_id, item.mimetype, item.original_name, item.downscaled) == (
        "F1",
        "image/png",
        "photo.png",
        False,
    )
    assert result.skipped == ()
    assert fetch.calls == [("https://files.example.test/F1", {"Authorization": "Bearer xoxb-t"})]


def test_tz_changes_date_directory(tmp_path: Path) -> None:
    event = {"channel": "C1", "ts": _TS, "files": [_file("F1")]}
    result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=FakeFetch())
    assert result.saved[0].path.parent == tmp_path / "C1" / "2024-01-01"


_MAX_BYTES = 20_971_520


def test_oversized_uses_largest_thumbnail_and_logs_selection(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#8351: thumbnail URL priority unchanged."""
    fetch = FakeFetch()
    event = {
        "channel": "C1",
        "ts": _TS,
        "files": [
            _file(
                "F1",
                size=_MAX_BYTES + 1,
                thumb_1024="https://files.example.test/F1_1024.png",
                thumb_360="https://files.example.test/F1_360.png",
            )
        ],
    }
    with caplog.at_level(logging.DEBUG, logger="mltgnt.media.slack.media_store"):
        result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch)
    assert len(result.saved) == 1
    assert fetch.calls == [("https://files.example.test/F1_1024.png", {})]
    assert any("thumb_1024" in r.message for r in caplog.records if r.levelno == logging.DEBUG)


def test_oversized_without_thumbnail_returns_skipped_metadata(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#8357 AC1."""
    fetch = FakeFetch()
    event = {
        "channel": "C1",
        "ts": _TS,
        "files": [
            _file(
                "F1",
                size=_MAX_BYTES + 1,
                mimetype="image/png",
                name="big.png",
            )
        ],
    }
    with caplog.at_level(logging.DEBUG, logger="mltgnt.media.slack.media_store"):
        result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch)
    assert result.saved == ()
    assert len(result.skipped) == 1
    skipped = result.skipped[0]
    assert (skipped.file_id, skipped.original_name, skipped.mimetype, skipped.size, skipped.reason) == (
        "F1",
        "big.png",
        "image/png",
        _MAX_BYTES + 1,
        "oversized",
    )
    assert fetch.calls == []
    assert not list(tmp_path.rglob("*"))
    assert any("no thumbnail" in r.message for r in caplog.records if r.levelno == logging.DEBUG)


def test_missing_download_url_returns_no_url(tmp_path: Path) -> None:
    """#8357 AC2."""
    fetch = FakeFetch()
    event = {
        "channel": "C1",
        "ts": _TS,
        "files": [_file("F3", url_private_download=None, url_private=None)],
    }
    result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch)
    assert result.saved == ()
    assert len(result.skipped) == 1
    assert result.skipped[0].reason == "no_url"
    assert fetch.calls == []


def test_fetch_exception_returns_download_failed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#8357 AC3; #10216 AC1."""
    url = "https://files.example.test/F4"
    fetch = FakeFetch(fail={url})
    event = {"channel": "C1", "ts": _TS, "files": [_file("F4")]}
    caplog.set_level(logging.ERROR, logger="mltgnt.media.slack.media_store")
    result = media_store.save_images(
        event, dest_root=tmp_path, tz=UTC, token="xoxb-secret", fetch=fetch
    )
    assert result.saved == ()
    assert len(result.skipped) == 1
    assert result.skipped[0].reason == "download_failed"
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    joined = " ".join(r.message for r in caplog.records)
    assert "xoxb" not in joined
    assert url not in joined


def test_write_oserror_returns_write_failed(tmp_path: Path) -> None:
    """#8357 AC4."""
    blocker = tmp_path / "C1"
    blocker.write_text("not a dir", encoding="utf-8")
    event = {"channel": "C1", "ts": _TS, "files": [_file("F1")]}
    result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=FakeFetch())
    assert result.saved == ()
    assert len(result.skipped) == 1
    assert result.skipped[0].reason == "write_failed"


def test_downloaded_data_over_limit_returns_oversized(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#8357 AC5."""
    fetch = FakeFetch(data=b"x" * (_MAX_BYTES + 1))
    event = {"channel": "C1", "ts": _TS, "files": [_file("F1", size=1)]}
    with caplog.at_level(logging.DEBUG, logger="mltgnt.media.slack.media_store"):
        result = media_store.save_images(
            event, dest_root=tmp_path, tz=UTC, fetch=fetch, max_bytes=_MAX_BYTES
        )
    assert result.saved == ()
    assert len(result.skipped) == 1
    assert result.skipped[0].reason == "oversized"
    assert not list(tmp_path.rglob("*"))
    assert any(
        "downloaded data over limit" in r.message
        for r in caplog.records
        if r.levelno == logging.DEBUG
    )


def test_oversized_thumbnail_is_saved_as_downscaled(tmp_path: Path) -> None:
    """#8357 AC6."""
    fetch = FakeFetch()
    event = {
        "channel": "C1",
        "ts": _TS,
        "files": [
            _file(
                "F1",
                size=_MAX_BYTES + 1,
                thumb_480="https://files.example.test/F1_480.png",
            )
        ],
    }
    result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch)
    assert result.skipped == ()
    assert len(result.saved) == 1
    assert result.saved[0].downscaled is True


def test_non_image_is_excluded_from_both_result_groups(tmp_path: Path) -> None:
    """#8357 AC7."""
    fetch = FakeFetch()
    event = {"channel": "C1", "ts": _TS, "files": [_file("F1", mimetype="text/plain")]}
    result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch)
    assert result.saved == ()
    assert result.skipped == ()
    assert fetch.calls == []


def test_mixed_images_partition_ids_in_input_order(tmp_path: Path) -> None:
    """#8357 AC8."""
    fail_url = "https://files.example.test/F4"
    fetch = FakeFetch(fail={fail_url})
    event = {
        "channel": "C1",
        "ts": _TS,
        "files": [
            _file("F1"),
            _file("F3", url_private_download=None, url_private=None),
            _file("F4"),
        ],
    }
    result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch)
    assert [s.file_id for s in result.saved] == ["F1"]
    assert [s.file_id for s in result.skipped] == ["F3", "F4"]
    assert [s.reason for s in result.skipped] == ["no_url", "download_failed"]
    all_ids = {s.file_id for s in result.saved} | {s.file_id for s in result.skipped}
    assert all_ids == {"F1", "F3", "F4"}


def test_no_files_returns_empty_result(tmp_path: Path) -> None:
    """#8357 AC9."""
    empty = media_store.SaveImagesResult(saved=(), skipped=())
    assert media_store.save_images({}, dest_root=tmp_path, tz=UTC, fetch=FakeFetch()) == empty
    assert (
        media_store.save_images({"files": []}, dest_root=tmp_path, tz=UTC, fetch=FakeFetch())
        == empty
    )


def test_within_limit_uses_original_download_urls(tmp_path: Path) -> None:
    """#8351: URL priority unchanged."""
    fetch = FakeFetch()
    event = {
        "channel": "C1",
        "ts": _TS,
        "files": [
            _file(
                "F1",
                size=_MAX_BYTES,
                url_private_download="https://files.example.test/F1_dl",
                url_private="https://files.example.test/F1_pr",
            ),
            _file(
                "F2",
                size=1,
                url_private_download=None,
                url_private="https://files.example.test/F2_pr",
            ),
        ],
    }
    result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch)
    assert len(result.saved) == 2
    assert [url for url, _ in fetch.calls] == [
        "https://files.example.test/F1_dl",
        "https://files.example.test/F2_pr",
    ]


def test_thumbnail_url_extension_controls_saved_mimetype(tmp_path: Path) -> None:
    """#8351: thumbnail extension mapping unchanged."""
    fetch = FakeFetch()
    event = {
        "channel": "C1",
        "ts": _TS,
        "files": [
            _file(
                "F1",
                size=_MAX_BYTES + 1,
                mimetype="image/png",
                thumb_720="https://files.example.test/F1_720.jpg?origin=slack",
            )
        ],
    }
    result = media_store.save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch)
    assert len(result.saved) == 1
    assert result.saved[0].path.name.endswith(".jpg")
    assert result.saved[0].mimetype == "image/jpeg"


def test_thumbnail_download_uses_bearer_token(tmp_path: Path) -> None:
    """#8351 AC6 token on thumbnail fetch."""
    fetch = FakeFetch()
    event = {
        "channel": "C1",
        "ts": _TS,
        "files": [
            _file(
                "F1",
                size=_MAX_BYTES + 1,
                thumb_480="https://files.example.test/F1_480.png",
            )
        ],
    }
    media_store.save_images(
        event, dest_root=tmp_path, tz=UTC, token="xoxb-test", fetch=fetch
    )
    assert fetch.calls == [("https://files.example.test/F1_480.png", {"Authorization": "Bearer xoxb-test"})]


def test_safe_filename(tmp_path: Path) -> None:
    assert media_store.safe_filename("F1", "../../etc/passwd", ".png", tmp_path) == "F1_passwd.png"
    assert media_store.safe_filename("F1", "....", ".png", tmp_path) == "F1_F1.png"
    assert media_store.safe_filename("F1", 'a:b*c?"<>|.png', ".png", tmp_path) == "F1_abc.png"
    (tmp_path / "F1.png").write_bytes(b"")
    (tmp_path / "F1_1.png").write_bytes(b"")
    assert media_store.safe_filename("F1", None, ".png", tmp_path) == "F1_2.png"


def test_ext_from_mimetype() -> None:
    assert media_store.ext_from_mimetype("image/jpeg") == ".jpg"
    assert media_store.ext_from_mimetype("image/x-icon; q=1") == ".x-icon"
    assert media_store.ext_from_mimetype("image/") == ".bin"
