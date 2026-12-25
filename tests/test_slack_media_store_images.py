"""Tests for saving Slack image attachments."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

from mltgnt.media.slack.media_store import save_images

JST = timezone(timedelta(hours=9))
MAX = 50


class _Fetch:
    """Fake fetch: returns bytes derived from the URL; raises for URLs in ``fail``."""

    def __init__(self, fail: tuple[str, ...] = ()) -> None:
        self.urls: list[str] = []
        self.fail = fail

    def __call__(self, url: str, headers: object) -> bytes:
        self.urls.append(url)
        if url in self.fail:
            raise OSError("boom")
        return b"data:" + url.encode()


def _img(fid: str, **kw: object) -> dict:
    f: dict = {
        "id": fid,
        "name": f"{fid}.png",
        "mimetype": "image/png",
        "size": 10,
        "url_private": f"https://files.example/{fid}",
    }
    f.update(kw)
    return f


def _run(files: list, tmp_path: Path, fetch: _Fetch, **kw: object):
    event = {"channel": "C1", "ts": "1700000000.000100", "files": files}
    event.update(kw.pop("event_extra", {}))  # type: ignore[arg-type]
    return save_images(event, dest_root=tmp_path, tz=UTC, fetch=fetch, max_bytes=MAX, **kw)  # type: ignore[arg-type]


def test_only_images_are_saved_and_non_images_not_fetched(tmp_path: Path) -> None:
    fetch = _Fetch()
    files = [
        _img("F1", mimetype="application/pdf", url_private="https://files.example/pdf"),
        _img("F2"),
    ]
    res = _run(files, tmp_path, fetch)
    assert [s.file_id for s in res.saved] == ["F2"]
    assert res.skipped == ()
    assert fetch.urls == ["https://files.example/F2"]


def test_event_without_files_is_empty_and_creates_nothing(tmp_path: Path) -> None:
    fetch = _Fetch()
    root = tmp_path / "root"
    res = save_images({"channel": "C1", "ts": "1700000000.0"}, dest_root=root, tz=UTC, fetch=fetch)
    assert res.saved == () and res.skipped == ()
    assert not root.exists()
    assert fetch.urls == []


def test_oversized_with_thumbnail_is_saved_downscaled(tmp_path: Path) -> None:
    fetch = _Fetch()
    f = _img("F1", size=MAX + 1, thumb_480="https://files.example/t/F1_480.jpg")
    res = _run([f], tmp_path, fetch)
    assert res.skipped == ()
    (saved,) = res.saved
    assert saved.downscaled is True
    assert saved.path.suffix == ".jpg"
    assert saved.mimetype == "image/jpeg"
    assert saved.path.read_bytes() == b"data:https://files.example/t/F1_480.jpg"
    assert fetch.urls == ["https://files.example/t/F1_480.jpg"]


def test_oversized_without_thumbnail_is_skipped(tmp_path: Path) -> None:
    fetch = _Fetch()
    res = _run([_img("F1", size=MAX + 1)], tmp_path, fetch)
    assert res.saved == ()
    (sk,) = res.skipped
    assert (sk.file_id, sk.reason) == ("F1", "oversized")
    assert fetch.urls == []


def test_within_limit_without_url_is_skipped_no_url(tmp_path: Path) -> None:
    f = _img("F1")
    del f["url_private"]
    fetch = _Fetch()
    res = _run([f], tmp_path, fetch)
    assert res.saved == ()
    (sk,) = res.skipped
    assert sk.reason == "no_url"
    assert fetch.urls == []


def test_download_url_prefers_private_download(tmp_path: Path) -> None:
    fetch = _Fetch()
    res = _run([_img("F1", url_private_download="https://files.example/dl")], tmp_path, fetch)
    assert len(res.saved) == 1
    assert fetch.urls == ["https://files.example/dl"]


def test_file_name_is_sanitised_and_collisions_get_suffix(tmp_path: Path) -> None:
    fetch = _Fetch()
    bad = 'we?ird:<na*me>|"x".png'
    f1 = _img("F1", name=bad, url_private="https://files.example/one")
    f2 = _img("F1", name=bad, url_private="https://files.example/two")
    res = _run([f1, f2], tmp_path, fetch)
    a, b = (s.path for s in res.saved)
    for p in (a, b):
        assert not set('/\\:*?"<>|') & set(p.name)
    assert a != b
    assert b.name == a.stem + "_1" + a.suffix
    assert a.read_bytes() == b"data:https://files.example/one"
    assert b.read_bytes() == b"data:https://files.example/two"


def test_failed_download_is_skipped_and_later_images_saved(tmp_path: Path) -> None:
    fetch = _Fetch(fail=("https://files.example/F2",))
    res = _run([_img("F1"), _img("F2"), _img("F3")], tmp_path, fetch)
    assert [s.file_id for s in res.saved] == ["F1", "F3"]
    (sk,) = res.skipped
    assert (sk.file_id, sk.reason) == ("F2", "download_failed")


def test_destination_directory_uses_event_date_in_given_tz(tmp_path: Path) -> None:
    # 2023-11-14 23:00:00 UTC == 2023-11-15 08:00:00 +09:00
    ts = str(int(datetime(2023, 11, 14, 23, 0, tzinfo=UTC).timestamp())) + ".000100"
    event = {"channel": "CHAN", "ts": ts, "files": [_img("F1")]}
    utc_res = save_images(event, dest_root=tmp_path / "u", tz=UTC, fetch=_Fetch(), max_bytes=MAX)
    jst_res = save_images(event, dest_root=tmp_path / "j", tz=JST, fetch=_Fetch(), max_bytes=MAX)
    assert utc_res.saved[0].path.parent == tmp_path / "u" / "CHAN" / "2023-11-14"
    assert jst_res.saved[0].path.parent == tmp_path / "j" / "CHAN" / "2023-11-15"
