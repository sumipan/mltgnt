from pathlib import Path

import pytest

from mltgnt.exceptions import ConfigError
from mltgnt.media.hub.client import UrllibTransport
from mltgnt.media.hub.config import HubMediaConfig
from mltgnt.media.hub.server import load_server_config
from mltgnt.media.slack.app import _token


def _hub_config(tmp_path: Path) -> Path:
    p = tmp_path / "hub.yaml"
    p.write_text(
        "store_dir: /tmp/hub\nrooms:\n  - general\ntoken_env:\n  host1: MLTGNT_T_HUB\n",
        encoding="utf-8",
    )
    return p


def _client_config(tmp_path: Path) -> HubMediaConfig:
    return HubMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        hub_url="http://localhost:1",
        host_id="hostA",
        token_env="MLTGNT_T_HUB",
        rooms=("lobby",),
    )


def test_slack_token_explicit_environ(monkeypatch):
    monkeypatch.setenv("MLTGNT_T_SLACK", "proc")
    assert _token({"MLTGNT_T_SLACK": "given"}, "MLTGNT_T_SLACK") == "given"
    with pytest.raises(RuntimeError):
        _token({}, "MLTGNT_T_SLACK")


def test_transport_explicit_environ(monkeypatch, tmp_path):
    monkeypatch.setenv("MLTGNT_T_HUB", "proc")
    cfg = _client_config(tmp_path)
    assert UrllibTransport(cfg, environ={"MLTGNT_T_HUB": "given"})._token() == "given"
    assert UrllibTransport(cfg, environ={})._token() is None


def test_transport_live_environ(monkeypatch, tmp_path):
    monkeypatch.delenv("MLTGNT_T_HUB", raising=False)
    t = UrllibTransport(_client_config(tmp_path))
    monkeypatch.setenv("MLTGNT_T_HUB", "later")
    assert t._token() == "later"


def test_server_config_explicit_environ(monkeypatch, tmp_path):
    monkeypatch.setenv("MLTGNT_T_HUB", "proc")
    path = _hub_config(tmp_path)
    with pytest.raises(ConfigError):
        load_server_config(path, environ={})
    assert load_server_config(path, environ={"MLTGNT_T_HUB": "x"}) is not None
