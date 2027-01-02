from pathlib import Path

import pytest

from mltgnt.exceptions import MediaConfigError
from mltgnt.media._core.config import MediaConfig
from mltgnt.media.hub.config import HubMediaConfig
from mltgnt.media.slack.config import SlackMediaConfig
from mltgnt.media.webchat.config import WebChatMediaConfig


def _base(tmp_path: Path) -> dict:
    return {"state_dir": tmp_path / "s", "pending_dir": tmp_path / "p", "events_dir": tmp_path / "e"}


def _build(cls, tmp_path, **kw):
    base = _base(tmp_path)
    if cls is HubMediaConfig:
        kw = {"hub_url": "http://127.0.0.1:8000", "host_id": "h1", "token_env": "HUB_TOKEN", "rooms": ("r1",), **kw}
    if cls is WebChatMediaConfig:
        kw = {"store_dir": tmp_path / "w", **kw}
    return cls(**base, **kw)


CLASSES = [MediaConfig, HubMediaConfig, SlackMediaConfig, WebChatMediaConfig]


@pytest.mark.parametrize("cls", CLASSES)
def test_negative_progress_interval_rejected(cls, tmp_path):
    with pytest.raises(MediaConfigError) as exc:
        _build(cls, tmp_path, progress_min_interval_sec=-1)
    assert exc.value.code == "MEDIA_CONFIG_INVALID"
    assert "progress_min_interval_sec" in exc.value.hint


@pytest.mark.parametrize("cls", CLASSES)
def test_defaults_and_zero_accepted(cls, tmp_path):
    _build(cls, tmp_path)
    assert _build(cls, tmp_path, progress_min_interval_sec=0).progress_min_interval_sec == 0


def test_negative_max_upload_bytes_rejected(tmp_path):
    with pytest.raises(MediaConfigError) as exc:
        _build(WebChatMediaConfig, tmp_path, max_upload_bytes=-1)
    assert "max_upload_bytes" in exc.value.hint


def test_zero_max_upload_bytes_accepted(tmp_path):
    assert _build(WebChatMediaConfig, tmp_path, max_upload_bytes=0).max_upload_bytes == 0


def test_hub_existing_positive_check_kept(tmp_path):
    with pytest.raises(MediaConfigError, match="must be positive"):
        _build(HubMediaConfig, tmp_path, poll_interval_sec=0)
