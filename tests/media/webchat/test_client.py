"""mltgnt.media.webchat.client (#4032): the MediaClient contract over the store."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from mltgnt.interfaces import id_map
from mltgnt.interfaces.media import MediaClient, Status
from mltgnt.media.webchat.client import WebChatClient
from mltgnt.media.webchat.config import WebChatChannel, WebChatMediaConfig
from mltgnt.media.webchat.store import WebChatStore


def _native(message_id: str) -> str:
    return id_map.resolve_message_id(message_id)[1]


def _config(tmp_path: Path) -> WebChatMediaConfig:
    return WebChatMediaConfig(
        state_dir=tmp_path / "s", pending_dir=tmp_path / "p", events_dir=tmp_path / "e", store_dir=tmp_path / "w"
    )


def test_config_defaults(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert (config.host, config.port, config.space_id) == ("127.0.0.1", 8765, "webchat")
    assert config.store_dir == tmp_path / "w"


def test_satisfies_media_client(tmp_path: Path) -> None:
    assert isinstance(WebChatClient(_config(tmp_path)), MediaClient)


def test_post_returns_hex_id_and_stores_the_message(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path))
    message_id = client.post("hello", "webchat", "t1")
    assert message_id is not None
    native = _native(message_id)
    assert len(native) == 32
    int(native, 16)
    row = client.store.latest(native)
    assert row is not None
    assert (row["author"], row["text"], row["thread_ts"], row["kind"]) == ("assistant", "hello", "t1", "message")


def test_post_without_thread_has_no_thread_ts(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path), author="bot")
    message_id = client.post("hello", "webchat")
    assert message_id is not None
    row = client.store.latest(_native(message_id))
    assert row is not None and row["thread_ts"] is None and row["author"] == "bot"


def test_update_and_set_status_append_rows(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path))
    message_id = client.post("v1", "webchat")
    assert message_id is not None
    assert client.update(message_id, "v2") is True
    assert client.set_status(message_id, Status.DONE) is True
    rows = client.store.read(client.store.today())
    assert len(rows) == 1
    assert (rows[0]["text"], rows[0]["status"], rows[0]["kind"]) == ("v2", "done", "status")


def test_unknown_message_id_is_false(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path))
    assert client.update("missing", "x") is False
    assert client.set_status("missing", Status.WORKING) is False


def test_upload_is_unsupported(tmp_path: Path) -> None:
    assert WebChatClient(_config(tmp_path)).upload("file.txt", "webchat") is False


def test_io_failure_is_none_or_false(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    client = WebChatClient(_config(tmp_path), store=WebChatStore(blocker / "store"))
    assert client.post("hello", "webchat") is None


def test_revise_failure_is_false(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path))
    message_id = client.post("v1", "webchat")
    assert message_id is not None
    day_file = client.store.path_for(client.store.today())
    day_file.chmod(0o444)
    try:
        assert client.update(message_id, "v2") is False
    finally:
        day_file.chmod(0o644)


def test_react_appends_reaction_row(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path))
    message_id = client.post("hello", "webchat")
    assert message_id is not None
    assert client.react(message_id, "bulb") is True
    row = client.store.latest(_native(message_id))
    assert row is not None and row["reactions"] == ["bulb"]


def test_react_unknown_message_is_false(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path))
    assert client.react("missing", "bulb") is False


def test_post_silent_extra_written_only_when_true(tmp_path: Path) -> None:
    """Issue #8287 AC5."""
    client = WebChatClient(_config(tmp_path))
    silent_id = client.post("quiet", "webchat", extra={"silent": True})
    plain_id = client.post("loud", "webchat")
    assert silent_id is not None and plain_id is not None
    silent_row = client.store.latest(_native(silent_id))
    plain_row = client.store.latest(_native(plain_id))
    assert silent_row is not None and silent_row.get("silent") is True
    assert plain_row is not None and "silent" not in plain_row


def test_post_ignores_extra(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path))
    message_id = client.post("hello", "webchat", extra={"username": "bot", "blocks": []})
    assert message_id is not None
    row = client.store.latest(_native(message_id))
    assert row is not None and row["text"] == "hello"


def test_post_extra_author_and_display_are_written_to_the_row(tmp_path: Path) -> None:
    """Issue #5956 AC1."""
    client = WebChatClient(_config(tmp_path))
    message_id = client.post(
        "hi",
        "webchat",
        extra={
            "author": "remote/persona-a",
            "display": {"name": "Persona A", "icon_url": "https://example.test/a.png"},
        },
    )
    assert message_id is not None
    row = client.store.latest(_native(message_id))
    assert row is not None
    assert row["author"] == "remote/persona-a"
    assert row["display"] == {"name": "Persona A", "icon_url": "https://example.test/a.png"}


@pytest.mark.parametrize(
    "extra",
    [
        {"display": "Persona A"},
        {"display": {"name": "A", "icon_url": "javascript:alert(1)"}},
    ],
)
def test_post_extra_invalid_display_is_dropped_with_warning(
    tmp_path: Path, extra: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #5956 AC2."""
    caplog.set_level(logging.WARNING)
    client = WebChatClient(_config(tmp_path))
    message_id = client.post("hi", "webchat", extra=extra)
    assert message_id is not None
    row = client.store.latest(_native(message_id))
    assert row is not None
    assert "display" not in row
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "display" in warnings[0].message
    assert "icon_url" in warnings[0].message


def test_post_extra_display_drops_unknown_keys(tmp_path: Path) -> None:
    client = WebChatClient(_config(tmp_path))
    message_id = client.post("hi", "webchat", extra={"display": {"name": "Persona A", "color": "red"}})
    assert message_id is not None
    row = client.store.latest(_native(message_id))
    assert row is not None
    assert row["display"] == {"name": "Persona A"}


def test_post_extra_non_str_author_falls_back_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #5956 AC3."""
    caplog.set_level(logging.WARNING)
    client = WebChatClient(_config(tmp_path))
    message_id = client.post("hi", "webchat", extra={"author": 123})
    assert message_id is not None
    row = client.store.latest(_native(message_id))
    assert row is not None
    assert row["author"] == "assistant"
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1


def test_upload_posts_an_image_message(tmp_path: Path) -> None:
    image = tmp_path / "chart.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n0000")
    client = WebChatClient(_config(tmp_path), author="bot")
    assert client.upload(str(image), "webchat", thread="root") is True
    (row,) = [r for r in client.store.read_all() if r.get("files")]
    assert row["author"] == "bot"
    assert row["text"] == ""
    assert row["thread_ts"] == "root"
    (entry,) = row["files"]
    assert entry["name"] == "chart.png"
    assert entry["content_type"] == "image/png"


def test_upload_missing_file_is_false(tmp_path: Path) -> None:
    assert WebChatClient(_config(tmp_path)).upload(str(tmp_path / "nope.png"), "webchat") is False


def _multi_channel_config(tmp_path: Path) -> WebChatMediaConfig:
    root = tmp_path / "root"
    return WebChatMediaConfig(
        state_dir=root / "s",
        pending_dir=root / "p",
        events_dir=root / "e",
        store_dir=root / "chat" / "channel",
        channel_slug="main",
        channel_name="Main",
        channels=(WebChatChannel(slug="side", name="Side", author="persona-a"),),
    )


def test_post_routes_by_space_to_the_channel_store(tmp_path: Path) -> None:
    """Issue #7201 AC3."""
    config = _multi_channel_config(tmp_path)
    client = WebChatClient(config)
    assert client.post("a", "webchat") is not None
    assert client.post("b", "webchat.side") is not None
    default_rows = [r["text"] for r in client.store_for("webchat").read_all()]
    side_rows = [r["text"] for r in client.store_for("webchat.side").read_all()]
    assert default_rows == ["a"]
    assert side_rows == ["b"]
    side_jsonl = list((tmp_path / "root" / "chat" / "channels" / "side").glob("*.jsonl"))
    assert len(side_jsonl) >= 1
    default_texts = [r["text"] for r in client.store_for("webchat").read_all()]
    assert "b" not in default_texts


def test_post_unknown_space_writes_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Issue #7201 AC4."""
    caplog.set_level(logging.WARNING)
    config = _multi_channel_config(tmp_path)
    client = WebChatClient(config)
    client.post("warm", "webchat")
    counts_before = {ch.space_id: len(client.store_for(ch.space_id).read_all()) for ch in config.resolved_channels}
    caplog.clear()
    assert client.post("x", "other") is None
    counts_after = {ch.space_id: len(client.store_for(ch.space_id).read_all()) for ch in config.resolved_channels}
    assert counts_before == counts_after
    assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1
    image = tmp_path / "chart.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n0000")
    assert client.upload(str(image), "other") is False


def test_post_author_precedence_extra_channel_client(tmp_path: Path) -> None:
    """Issue #7201 AC5."""
    config = _multi_channel_config(tmp_path)
    client = WebChatClient(config, author="assistant")
    mid_side = client.post("b", "webchat.side")
    assert mid_side is not None
    row = client.store_for("webchat.side").latest(_native(mid_side))
    assert row is not None and row["author"] == "persona-a"
    mid = client.post("b", "webchat.side", extra={"author": "persona-b"})
    assert mid is not None
    row = client.store_for("webchat.side").latest(_native(mid))
    assert row is not None and row["author"] == "persona-b"
    mid_default = client.post("a", "webchat")
    assert mid_default is not None
    row = client.store_for("webchat").latest(_native(mid_default))
    assert row is not None and row["author"] == "assistant"


def test_update_status_react_find_the_message_channel(tmp_path: Path) -> None:
    """Issue #7201 AC6."""
    config = _multi_channel_config(tmp_path)
    client = WebChatClient(config)
    message_id = client.post("v1", "webchat.side")
    assert message_id is not None
    default_count = len(client.store_for("webchat").read_all())
    assert client.update(message_id, "v2") is True
    assert client.set_status(message_id, Status.DONE) is True
    assert client.react(message_id, "eyes") is True
    row = client.store_for("webchat.side").latest(_native(message_id))
    assert row is not None
    assert (row["text"], row["status"], row["reactions"]) == ("v2", "done", ["eyes"])
    assert len(client.store_for("webchat").read_all()) == default_count


def test_update_targets_store_for_message_space(tmp_path: Path) -> None:
    """Issue #9899 AC4."""
    shared = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"
    config = _multi_channel_config(tmp_path)
    client = WebChatClient(config)
    default_store = client.store_for("webchat")
    side_store = client.store_for("webchat.side")
    assert default_store is not None and side_store is not None
    default_store.append(message_id=shared, author="assistant", text="a")
    side_store.append(message_id=shared, author="assistant", text="b")
    composite = id_map.to_message_id("webchat.side", shared)
    assert client.update(composite, "only side") is True
    assert side_store.latest(shared)["text"] == "only side"
    assert default_store.latest(shared)["text"] == "a"
