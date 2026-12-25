from datetime import date
from pathlib import Path

import pytest

from mltgnt.media.hub.server import _validate_identifier
from mltgnt.media.webchat.app import parse_event_id, safe_asset_path


def test_safe_asset_path_accepts_direct_file(tmp_path: Path) -> None:
    f = tmp_path / "x.png"
    f.write_bytes(b"x")
    assert safe_asset_path(tmp_path, "x.png") == f.resolve()


@pytest.mark.parametrize("name", ["../x.png", "a..b.png", "sub/x.png", "", "missing.png"])
def test_safe_asset_path_rejects(tmp_path: Path, name: str) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "x.png").write_bytes(b"x")
    (tmp_path / "a..b.png").write_bytes(b"x")
    assert safe_asset_path(tmp_path, name) is None


def test_parse_event_id_accepts() -> None:
    assert parse_event_id("2026-01-02:15") == (date(2026, 1, 2), 15)


@pytest.mark.parametrize("value", ["2026-01-02:-1", "2026-01-02", "bad:1", None])
def test_parse_event_id_rejects(value: str | None) -> None:
    assert parse_event_id(value) is None


def test_validate_identifier_accepts() -> None:
    assert _validate_identifier("room-1", field="room") == "room-1"


@pytest.mark.parametrize("value", ["a..b", "-x", "", "a" * 65])
def test_validate_identifier_rejects(value: str) -> None:
    with pytest.raises(ValueError):
        _validate_identifier(value, field="room")
