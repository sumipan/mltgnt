"""Tests for hub server config unknown-key errors."""

from pathlib import Path

import pytest

from mltgnt.exceptions import ConfigError
from mltgnt.media.hub.server import load_server_config


def test_unknown_top_level_key_raises_hub_unknown_key_with_hint(tmp_path: Path) -> None:
    config_path = tmp_path / "hub.yaml"
    config_path.write_text(
        "store_dir: /tmp/hub\n"
        "rooms:\n"
        "  - general\n"
        "token_env:\n"
        "  host1: HUB_TOKEN\n"
        "bogus_key: 1\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as exc_info:
        load_server_config(config_path, environ={"HUB_TOKEN": "secret"})

    exc = exc_info.value
    assert exc.code == "HUB_UNKNOWN_KEY"
    assert exc.hint == "Allowed: guard, host, port, rooms, store_dir, token_env, ttl_days"
    assert "bogus_key" in str(exc)


def test_unknown_guard_key_raises_hub_unknown_key_with_hint(tmp_path: Path) -> None:
    config_path = tmp_path / "hub.yaml"
    config_path.write_text(
        "store_dir: /tmp/hub\n"
        "rooms:\n"
        "  - general\n"
        "token_env:\n"
        "  host1: HUB_TOKEN\n"
        "guard:\n"
        "  unknown_guard_key: 5\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as exc_info:
        load_server_config(config_path, environ={"HUB_TOKEN": "secret"})

    exc = exc_info.value
    assert exc.code == "HUB_UNKNOWN_KEY"
    assert exc.hint == "Allowed: hop_limit, max_agent_run, min_interval_sec, room_daily_limit"
    assert "unknown_guard_key" in str(exc)


def test_unknown_key_message_keeps_close_match_suggestion(tmp_path: Path) -> None:
    config_path = tmp_path / "hub.yaml"
    config_path.write_text(
        "store_dir: /tmp/hub\n"
        "rooms:\n"
        "  - general\n"
        "token_env:\n"
        "  host1: HUB_TOKEN\n"
        "prot: 8790\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError) as exc_info:
        load_server_config(config_path, environ={"HUB_TOKEN": "secret"})

    message = str(exc_info.value)
    assert "prot" in message
    assert "did you mean 'port'" in message


def test_server_room_mapping_rejects_auto_reply(tmp_path: Path) -> None:
    config_path = tmp_path / "hub.yaml"
    config_path.write_text(
        "store_dir: /tmp/hub\n"
        "rooms:\n"
        "  - name: general\n"
        "    auto_reply: false\n"
        "token_env:\n"
        "  host1: HUB_TOKEN\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="unexpected room fields"):
        load_server_config(config_path, environ={"HUB_TOKEN": "secret"})
