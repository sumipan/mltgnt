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

    with pytest.raises(ConfigError) as exc_info:
        load_server_config(config_path, environ={"HUB_TOKEN": "secret"})
    assert exc_info.value.code == "HUB_UNKNOWN_KEY"
    hint = exc_info.value.hint or ""
    for key in ("guard", "name", "persist"):
        assert key in hint


_VALID_HEAD = "store_dir: /tmp/hub\nrooms:\n  - general\ntoken_env:\n  host1: HUB_TOKEN\n"


def test_non_utf8_config_via_cli_reports_error_with_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from mltgnt.cli.main import main

    path = tmp_path / "bad.yaml"
    path.write_bytes(b"store_dir: \xff\xfe\n")

    with pytest.raises(SystemExit) as exit_info:
        main(["hub", "serve", str(path)])

    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    lines = err.splitlines()
    assert any(
        line.startswith("error[CONFIG_INVALID]: ") and str(path) in line for line in lines
    )
    assert any(line.startswith("hint: ") for line in lines)
    assert "Traceback" not in err


def test_unreadable_config_path_has_hint(tmp_path: Path) -> None:
    for target in (tmp_path / "missing.yaml", tmp_path):
        with pytest.raises(ConfigError) as exc_info:
            load_server_config(target, environ={})
        assert str(target) in str(exc_info.value)
        assert exc_info.value.hint


@pytest.mark.parametrize(
    ("body", "message", "key"),
    [
        ("rooms:\n  - general\ntoken_env:\n  host1: HUB_TOKEN\n", "store_dir is required", "store_dir"),
        (_VALID_HEAD + 'port: "8790"\n', "port must be an integer", "port"),
        ("store_dir: /tmp/hub\nrooms: general\ntoken_env:\n  host1: HUB_TOKEN\n", "rooms must be a list", "rooms"),
        (_VALID_HEAD + "ttl_days: 0\n", "ttl_days must be an integer >= 1", "ttl_days"),
        ("store_dir: /tmp/hub\nrooms:\n  - general\ntoken_env: {}\n", "token_env must be a non-empty mapping", "token_env"),
    ],
)
def test_malformed_config_has_hint_and_unchanged_message(
    tmp_path: Path, body: str, message: str, key: str
) -> None:
    path = tmp_path / "hub.yaml"
    path.write_text(body, encoding="utf-8")

    with pytest.raises(ConfigError) as exc_info:
        load_server_config(path, environ={"HUB_TOKEN": "x"})

    exc = exc_info.value
    assert str(exc) == message
    assert exc.code == "CONFIG_INVALID"
    assert exc.hint
    assert key in exc.hint or key in str(exc)


def test_valid_config_loads_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "hub.yaml"
    path.write_text(_VALID_HEAD, encoding="utf-8")

    config = load_server_config(path, environ={"HUB_TOKEN": "x"})

    assert config.rooms == ("general",)
    assert config.port == 8790
    assert config.ttl_days == 7
    assert dict(config.token_env) == {"host1": "HUB_TOKEN"}


def test_token_values_never_appear_in_errors(tmp_path: Path) -> None:
    secret = "tok-s3cret-value"
    path = tmp_path / "hub.yaml"
    path.write_text(_VALID_HEAD + "port: 0\n", encoding="utf-8")
    with pytest.raises(ConfigError) as exc_info:
        load_server_config(path, environ={"HUB_TOKEN": secret})
    assert secret not in str(exc_info.value)
    assert secret not in (exc_info.value.hint or "")

    path.write_text(
        "store_dir: /tmp/hub\nrooms:\n  - general\ntoken_env:\n  host1: OTHER_TOKEN\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as exc_info:
        load_server_config(path, environ={"HUB_TOKEN": secret})
    assert "missing environment variable: OTHER_TOKEN" == str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert secret not in (exc_info.value.hint or "")
    assert "OTHER_TOKEN" in (exc_info.value.hint or "")


def _dup_config(tmp_path: Path, var_b: str) -> Path:
    path = tmp_path / "hub.yaml"
    path.write_text(
        f"store_dir: /tmp/hub\nrooms:\n  - general\ntoken_env:\n  hosta: TOK_A\n  hostb: {var_b}\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("var_b", ["TOK_B", "TOK_A"])
def test_duplicate_token_is_rejected(tmp_path: Path, var_b: str) -> None:
    secret = "tok-dup-s3cret"
    with pytest.raises(ConfigError) as exc_info:
        load_server_config(_dup_config(tmp_path, var_b), environ={"TOK_A": secret, "TOK_B": secret})
    assert "hosta" in str(exc_info.value) and "hostb" in str(exc_info.value)
    assert secret not in str(exc_info.value)
    assert secret not in (exc_info.value.hint or "")


def test_distinct_tokens_load(tmp_path: Path) -> None:
    config = load_server_config(_dup_config(tmp_path, "TOK_B"), environ={"TOK_A": "a", "TOK_B": "b"})
    assert set(config.token_env) == {"hosta", "hostb"}
