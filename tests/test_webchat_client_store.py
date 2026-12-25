"""WebChatClient behaviour against real WebChatStore / WebChatFiles under tmp_path."""

from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.interfaces.id_map import resolve_message_id, to_message_id
from mltgnt.interfaces.media import Status
from mltgnt.media.webchat.client import WebChatClient
from mltgnt.media.webchat.config import WebChatChannel, WebChatMediaConfig
from mltgnt.media.webchat.files import WebChatFiles

CLIENT_AUTHOR = "client-bot"
SIDE_AUTHOR = "side-bot"
ICON = "https://example.com/icon.png"


@pytest.fixture
def config(tmp_path: Path) -> WebChatMediaConfig:
    return WebChatMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        store_dir=tmp_path / "store",
        files_dir=tmp_path / "files",
        channels=(WebChatChannel(slug="side", name="side", author=SIDE_AUTHOR),),
    )


@pytest.fixture
def client(config: WebChatMediaConfig) -> WebChatClient:
    return WebChatClient(config, author=CLIENT_AUTHOR)


@pytest.fixture
def main_space(config: WebChatMediaConfig) -> str:
    return config.space_id


@pytest.fixture
def side_space(config: WebChatMediaConfig) -> str:
    channel = config.channel_by_slug("side")
    assert channel is not None
    return channel.space_id


def _native(message_id: str) -> str:
    return resolve_message_id(message_id)[1]


def _rows(client: WebChatClient, space: str) -> list[dict]:
    store = client.store_for(space)
    assert store is not None
    return store.read_all()


def _latest(client: WebChatClient, space: str, message_id: str) -> dict:
    store = client.store_for(space)
    assert store is not None
    row = store.latest(_native(message_id))
    assert row is not None
    return row


def _image(tmp_path: Path, name: str = "pic.png", data: bytes = b"\x89PNGdata") -> Path:
    path = tmp_path / "src" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# 1. post


def test_post_appends_message_row_to_named_channel_only(client, main_space, side_space):
    message_id = client.post("hello", side_space)

    assert message_id is not None
    assert resolve_message_id(message_id)[0] == side_space
    rows = _rows(client, side_space)
    assert len(rows) == 1
    assert rows[0]["kind"] == "message"
    assert rows[0]["text"] == "hello"
    assert rows[0]["message_id"] == _native(message_id)
    assert _rows(client, main_space) == []


def test_post_returns_id_accepted_by_update(client, main_space):
    message_id = client.post("first", main_space)

    assert message_id is not None
    assert client.update(message_id, "second") is True


def test_post_stores_thread_as_thread_ts(client, main_space):
    message_id = client.post("reply", main_space, thread="parent-1")

    assert message_id is not None
    assert _rows(client, main_space)[0]["thread_ts"] == "parent-1"


def test_post_stores_silent_flag(client, main_space):
    client.post("quiet", main_space, extra={"silent": True})
    client.post("loud", main_space)

    quiet, loud = _rows(client, main_space)
    assert quiet["silent"] is True
    assert "silent" not in loud


def test_post_to_unknown_space_returns_none_and_writes_nothing(client, main_space, side_space):
    assert client.post("lost", "nowhere") is None

    assert _rows(client, main_space) == []
    assert _rows(client, side_space) == []


# 2. author and display


def test_post_default_channel_uses_client_author(client, main_space):
    client.post("hi", main_space)

    assert _rows(client, main_space)[0]["author"] == CLIENT_AUTHOR


def test_post_channel_author_overrides_client_author(client, side_space):
    client.post("hi", side_space)

    assert _rows(client, side_space)[0]["author"] == SIDE_AUTHOR


def test_post_extra_author_wins(client, main_space, side_space):
    client.post("a", main_space, extra={"author": "custom"})
    client.post("b", side_space, extra={"author": "custom"})

    assert _rows(client, main_space)[0]["author"] == "custom"
    assert _rows(client, side_space)[0]["author"] == "custom"


@pytest.mark.parametrize("bad", ["", "   ", 5, None, ["x"]])
def test_post_invalid_extra_author_falls_back(client, main_space, side_space, bad):
    client.post("a", main_space, extra={"author": bad})
    client.post("b", side_space, extra={"author": bad})

    assert _rows(client, main_space)[0]["author"] == CLIENT_AUTHOR
    assert _rows(client, side_space)[0]["author"] == SIDE_AUTHOR


def test_post_stores_valid_display(client, main_space):
    client.post("hi", main_space, extra={"display": {"name": "Alice", "icon_url": ICON}})

    assert _rows(client, main_space)[0]["display"] == {"name": "Alice", "icon_url": ICON}


@pytest.mark.parametrize(
    "bad",
    ["x", {"icon_url": "ftp://x"}, {}, {"name": None}],
)
def test_post_invalid_display_is_left_out_but_message_posted(client, main_space, bad):
    message_id = client.post("hi", main_space, extra={"display": bad})

    assert message_id is not None
    rows = _rows(client, main_space)
    assert len(rows) == 1
    assert rows[0]["text"] == "hi"
    assert "display" not in rows[0]


# 3. update / set_status


def test_update_changes_latest(client, main_space):
    message_id = client.post("old", main_space)
    assert message_id is not None

    assert client.update(message_id, "new") is True

    latest = _latest(client, main_space, message_id)
    assert latest["text"] == "new"
    assert latest["kind"] == "update"


def test_set_status_changes_latest(client, main_space):
    message_id = client.post("job", main_space)
    assert message_id is not None

    assert client.set_status(message_id, Status.DONE) is True

    latest = _latest(client, main_space, message_id)
    assert latest["status"] == "done"
    assert latest["kind"] == "status"
    assert latest["text"] == "job"


@pytest.mark.xfail(
    strict=True,
    reason="store.read_all() collapses rows to the latest per message id, so the original "
    "kind=message row is not listed after update / set_status",
)
def test_revisions_keep_original_message_row_in_read_all(client, main_space):
    message_id = client.post("old", main_space)
    assert message_id is not None
    client.update(message_id, "new")
    client.set_status(message_id, Status.DONE)

    kinds = [row["kind"] for row in _rows(client, main_space)]

    assert "message" in kinds


def test_update_and_set_status_unknown_id_return_false(client, main_space):
    client.post("keep", main_space)
    unknown = to_message_id(main_space, "does-not-exist")

    assert client.update(unknown, "x") is False
    assert client.set_status(unknown, Status.DONE) is False
    assert len(_rows(client, main_space)) == 1


# 4. react


def test_react_adds_reaction(client, main_space):
    message_id = client.post("hi", main_space)
    assert message_id is not None

    assert client.react(message_id, "thumbsup") is True

    assert "thumbsup" in _latest(client, main_space, message_id)["reactions"]


def test_react_works_on_other_channel(client, side_space):
    message_id = client.post("hi", side_space)
    assert message_id is not None

    assert client.react(message_id, "eyes") is True

    assert "eyes" in _latest(client, side_space, message_id)["reactions"]


def test_react_unknown_native_id_returns_false(client, main_space):
    assert client.react(to_message_id(main_space, "missing"), "x") is False


def test_react_unconfigured_space_returns_false(client, main_space):
    assert client.react(to_message_id("elsewhere", "abc"), "x") is False
    assert _rows(client, main_space) == []


def test_react_malformed_id_returns_false(client):
    with pytest.raises(ValueError):
        resolve_message_id("no-separator")

    assert client.react("no-separator", "x") is False
    assert client.update("no-separator", "x") is False


# 5. upload


def test_upload_copies_file_and_appends_row(client, config, main_space, tmp_path):
    src = _image(tmp_path, data=b"\x89PNGabc")

    assert client.upload(str(src), main_space) is True

    rows = _rows(client, main_space)
    assert len(rows) == 1
    assert rows[0]["text"] == ""
    assert rows[0]["kind"] == "message"
    assert rows[0]["author"] == CLIENT_AUTHOR
    entry = rows[0]["files"][0]
    stored = WebChatFiles(config.resolved_files_dir).path(entry["id"])
    assert stored is not None and stored.is_file()
    assert stored.read_bytes() == b"\x89PNGabc"
    assert tmp_path / "files" in stored.parents


def test_upload_to_channel_uses_channel_author_and_thread(client, side_space, main_space, tmp_path):
    src = _image(tmp_path)

    assert client.upload(str(src), side_space, thread="t1") is True

    row = _rows(client, side_space)[0]
    assert row["author"] == SIDE_AUTHOR
    assert row["thread_ts"] == "t1"
    assert _rows(client, main_space) == []


def test_upload_rejects_non_image(client, main_space, tmp_path):
    txt = _image(tmp_path, name="note.txt", data=b"hello")

    assert client.upload(str(txt), main_space) is False
    assert _rows(client, main_space) == []


def test_upload_rejects_missing_path(client, main_space, tmp_path):
    assert client.upload(str(tmp_path / "absent.png"), main_space) is False
    assert _rows(client, main_space) == []


def test_upload_rejects_empty_file(client, main_space, tmp_path):
    empty = _image(tmp_path, data=b"")

    assert client.upload(str(empty), main_space) is False
    assert _rows(client, main_space) == []


def test_upload_unknown_space_returns_false(client, main_space, side_space, tmp_path):
    src = _image(tmp_path)

    assert client.upload(str(src), "nowhere") is False
    assert _rows(client, main_space) == []
    assert _rows(client, side_space) == []
