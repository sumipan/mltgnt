"""API tests for the WebChat FastAPI app built by ``create_app``."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from datetime import date

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from mltgnt.media.webchat.app import create_app  # noqa: E402
from mltgnt.media.webchat.config import WebChatChannel, WebChatMediaConfig, WebPushConfig  # noqa: E402
from mltgnt.media.webchat.files import WebChatFiles  # noqa: E402
from mltgnt.media.webchat.inbound import DEFAULT_AUTHOR  # noqa: E402
from mltgnt.media.webchat.push import PushSubscriptionStore  # noqa: E402
from mltgnt.media.webchat.store import WebChatStore  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


class _Bridge:
    def __init__(self) -> None:
        self.events: list = []
        self.reactions: list = []

    def handle_event(self, event) -> None:
        self.events.append(event)

    def handle_reaction(self, reaction) -> None:
        self.reactions.append(reaction)


class _NoopWorker:
    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


@pytest.fixture
def config(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "ok.png").write_bytes(PNG)
    (tmp_path / "secret.png").write_bytes(PNG)
    return WebChatMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
        store_dir=tmp_path / "store",
        files_dir=tmp_path / "files",
        assets_dir=assets,
        channels=(WebChatChannel(slug="ops", name="Ops"),),
    )


@pytest.fixture
def bridge():
    return _Bridge()


@pytest.fixture
def store(tmp_path):
    return WebChatStore(tmp_path / "store")


@pytest.fixture
def files(tmp_path):
    return WebChatFiles(tmp_path / "files", max_bytes=64)


@pytest.fixture
def client(config, bridge, store, files):
    app = create_app(config, bridge, store=store, files=files, poll_interval_sec=0.01, stream_timeout_sec=0.05)
    return TestClient(app)


def _post(client, slug, text, **extra):
    return client.post(f"/api/c/{slug}/messages", json={"text": text, **extra})


def _frames(response_text: str) -> list[dict[str, str]]:
    out = []
    for block in response_text.split("\n\n"):
        fields = {}
        for line in block.split("\n"):
            key, sep, value = line.partition(":")
            if sep:
                fields[key] = value.strip()
        if "id" in fields:
            out.append(fields)
    return out


def _stream(client, last_event_id=None):
    headers = {} if last_event_id is None else {"Last-Event-ID": last_event_id}
    with client.stream("GET", "/api/c/general/stream", headers=headers) as resp:
        assert resp.status_code == 200
        return _frames("".join(resp.iter_text()))


# 1. posting messages


def test_post_stores_message_and_hands_turn_to_bridge(client, bridge, store):
    resp = _post(client, "general", "hi")
    assert resp.status_code == 202
    body = resp.json()
    rows = {r["message_id"]: r for r in store.read(store.today())}
    assert rows[body["message_id"]]["text"] == "hi"
    assert len(bridge.events) == 1
    assert bridge.events[0].text == "hi"
    assert bridge.events[0].conversation_id == body["conversation_id"]


def test_post_reply_returns_thread_ts(client):
    root = _post(client, "general", "root").json()
    reply = _post(client, "general", "reply", thread_ts=root["message_id"]).json()
    assert reply["thread_ts"] == root["message_id"]
    assert root["thread_ts"] is None


def test_post_rejects_non_json_body(client, bridge, store):
    resp = client.post("/api/c/general/messages", content=b"not json", headers={"content-type": "application/json"})
    assert resp.status_code == 422
    assert store.read(store.today()) == []
    assert bridge.events == []


def test_post_rejects_blank_text(client, bridge, store):
    resp = _post(client, "general", "   ")
    assert resp.status_code == 422
    assert store.read(store.today()) == []
    assert bridge.events == []


def test_post_unknown_channel_is_404(client):
    assert _post(client, "nope", "hi").status_code == 404


# 2. listing


def test_list_returns_only_requested_channel(client):
    _post(client, "general", "from general")
    _post(client, "ops", "from ops")
    general = client.get("/api/c/general/messages").json()
    ops = client.get("/api/c/ops/messages").json()
    assert [r["text"] for r in general] == ["from general"]
    assert [r["text"] for r in ops] == ["from ops"]


def test_list_limit_returns_recent_rows(client):
    for i in range(3):
        _post(client, "general", f"m{i}")
    rows = client.get("/api/c/general/messages?limit=2").json()
    assert [r["text"] for r in rows] == ["m1", "m2"]
    assert client.get("/api/c/general/messages?limit=10").status_code == 200


def test_list_before_cutoff_excludes_later_rows(client):
    _post(client, "general", "old")
    rows = client.get("/api/c/general/messages", params={"limit": 10, "before": "1999-01-01T00:00:00+00:00"}).json()
    assert rows == []


def test_list_unknown_channel_is_404(client):
    assert client.get("/api/c/nope/messages").status_code == 404


def test_list_bad_before_is_422(client):
    assert client.get("/api/c/general/messages?limit=5&before=yesterday").status_code == 422


# 3. reactions and bookmarks


def test_reaction_is_listed_and_handed_to_bridge(client, bridge):
    mid = _post(client, "general", "hello").json()["message_id"]
    resp = client.post(f"/api/c/general/messages/{mid}/reactions", json={"name": "+1"})
    assert resp.status_code == 200
    rows = client.get("/api/c/general/messages").json()
    assert rows[0]["reactions"] == ["+1"]
    assert len(bridge.reactions) == 1
    assert bridge.reactions[0].name == "+1"


def test_bookmark_is_listed(client):
    mid = _post(client, "general", "keep").json()["message_id"]
    resp = client.post(f"/api/c/general/messages/{mid}/bookmark", json={"bookmarked": True})
    assert resp.status_code == 200
    assert resp.json()["bookmarked"] is True
    assert client.get("/api/c/general/messages").json()[0]["bookmarked"] is True
    assert [r["message_id"] for r in client.get("/api/c/general/bookmarks").json()] == [mid]
    client.post(f"/api/c/general/messages/{mid}/bookmark", json={"bookmarked": False})
    assert client.get("/api/c/general/bookmarks").json() == []


def test_reaction_and_bookmark_unknown_id_is_404(client):
    assert client.post("/api/c/general/messages/missing/reactions", json={"name": "+1"}).status_code == 404
    assert client.post("/api/c/general/messages/missing/bookmark", json={"bookmarked": True}).status_code == 404


@pytest.mark.parametrize("body", [{"bookmarked": "yes"}, {"bookmarked": True, "x": 1}, [True]])
def test_bookmark_bad_body_is_422(client, body):
    mid = _post(client, "general", "x").json()["message_id"]
    assert client.post(f"/api/c/general/messages/{mid}/bookmark", json=body).status_code == 422


@pytest.mark.parametrize("body", [{"name": 1}, {"name": ""}, {"name": "+1", "x": 1}])
def test_reaction_bad_body_is_422(client, bridge, body):
    mid = _post(client, "general", "x").json()["message_id"]
    assert client.post(f"/api/c/general/messages/{mid}/reactions", json=body).status_code == 422
    assert bridge.reactions == []


def test_thread_lists_root_and_replies(client):
    root = _post(client, "general", "root").json()["message_id"]
    _post(client, "general", "reply", thread_ts=root)
    rows = client.get(f"/api/c/general/threads/{root}").json()
    assert [r["text"] for r in rows] == ["root", "reply"]


# 4. files and assets


def test_upload_is_stored_and_readable(client):
    resp = client.post("/files?name=a.png", content=PNG, headers={"content-type": "image/png"})
    assert resp.status_code == 201
    file_id = resp.json()["id"]
    got = client.get(f"/files/{file_id}")
    assert got.status_code == 200
    assert got.content == PNG


def test_upload_rejections(client, files):
    png = {"content-type": "image/png"}
    assert client.post("/files", content=b"text", headers={"content-type": "text/plain"}).status_code == 415
    assert client.post("/files", content=b"", headers=png).status_code == 422
    assert client.post("/files", content=b"\x00" * (files.max_bytes + 1), headers=png).status_code == 413


def test_uploaded_file_attaches_to_message(client, bridge):
    entry = client.post("/files?name=a.png", content=PNG, headers={"content-type": "image/png"}).json()
    resp = _post(client, "general", "pic", files=[{"id": entry["id"], "name": "a.png"}])
    assert resp.status_code == 202
    assert len(bridge.events[0].attachments) == 1
    assert _post(client, "general", "bad", files=[{"id": "2000-01-01/" + "0" * 32 + ".png"}]).status_code == 422


def test_unknown_file_is_404(client):
    assert client.get("/files/2000-01-01/" + "0" * 32 + ".png").status_code == 404


def test_assets_serve_safe_names_only(client):
    ok = client.get("/assets/ok.png")
    assert ok.status_code == 200
    assert ok.content == PNG
    assert client.get("/assets/..%2Fsecret.png").status_code == 404
    assert client.get("/assets/missing.png").status_code == 404


# 5. push subscriptions


@pytest.fixture
def push_parts(tmp_path, config):
    pytest.importorskip("pywebpush")
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from py_vapid import Vapid

    vapid = Vapid()
    vapid.generate_keys()
    scalar = vapid.private_key.private_numbers().private_value.to_bytes(32, "big")
    private = base64.urlsafe_b64encode(scalar).rstrip(b"=").decode()
    point = vapid.public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    public = base64.urlsafe_b64encode(point).rstrip(b"=").decode()
    push_config = replace(config, push=WebPushConfig(enabled=True, vapid_public_key=public, vapid_private_key=private))
    return push_config, PushSubscriptionStore(tmp_path / "push")


@pytest.fixture
def push_client(push_parts, bridge, store, files):
    push_config, push_store = push_parts
    app = create_app(
        push_config,
        bridge,
        store=store,
        files=files,
        poll_interval_sec=0.01,
        stream_timeout_sec=0.05,
        push_worker=_NoopWorker(),
        push_store=push_store,
    )
    return TestClient(app)


def _subscription(endpoint="https://push.example.invalid/abc"):
    return {"endpoint": endpoint, "keys": {"p256dh": "key", "auth": "auth"}}


def _endpoints(push_store):
    return [s["endpoint"] for s in push_store.active()]


def test_push_subscription_register_and_delete(push_client, push_parts):
    _, push_store = push_parts
    sub = _subscription()
    assert push_client.post("/push/subscriptions", json=sub).status_code == 204
    assert sub["endpoint"] in _endpoints(push_store)
    resp = push_client.request("DELETE", "/push/subscriptions", json={"endpoint": sub["endpoint"]})
    assert resp.status_code == 204
    assert sub["endpoint"] not in _endpoints(push_store)


@pytest.mark.parametrize(
    "payload",
    [
        {"endpoint": "http://push.example.invalid/abc", "keys": {"p256dh": "k", "auth": "a"}},
        {"endpoint": "https://push.example.invalid/abc"},
        {"endpoint": "https://push.example.invalid/abc", "keys": {"p256dh": "k"}},
        ["not", "an", "object"],
    ],
)
def test_push_subscription_rejects_bad_body(push_client, push_parts, payload):
    assert push_client.post("/push/subscriptions", json=payload).status_code == 422
    assert _endpoints(push_parts[1]) == []


def test_push_subscription_rejects_non_json(push_client):
    resp = push_client.post("/push/subscriptions", content=b"nope", headers={"content-type": "application/json"})
    assert resp.status_code == 422
    resp = push_client.request("DELETE", "/push/subscriptions", content=b"nope", headers={"content-type": "application/json"})
    assert resp.status_code == 422


def test_push_delete_rejects_bad_body(push_client):
    assert push_client.request("DELETE", "/push/subscriptions", json=["x"]).status_code == 422
    assert push_client.request("DELETE", "/push/subscriptions", json={}).status_code == 422


def test_push_public_key_is_served(push_client, push_parts):
    resp = push_client.get("/push/vapid-public-key")
    assert resp.status_code == 200
    assert resp.json() == {"public_key": push_parts[0].push.vapid_public_key}


def test_push_routes_absent_when_disabled(client):
    assert client.get("/push/vapid-public-key").status_code == 404
    assert client.post("/push/subscriptions", json=_subscription()).status_code in (404, 405)


# 6. stream


def test_stream_resumes_after_last_event_id(client, store):
    first = store.append(message_id="m1", author="bot", text="first")
    second = store.append(message_id="m2", author="bot", text="second")
    start = f"{store.today().isoformat()}:0"
    frames = _stream(client, start)
    assert [json_text(f)["text"] for f in frames] == [first["text"], second["text"]]
    resumed = _stream(client, frames[0]["id"])
    assert [json_text(f)["text"] for f in resumed] == ["second"]


def test_stream_without_valid_id_starts_at_end_of_today(client, store):
    store.append(message_id="m1", author="bot", text="first")
    store.append(message_id="m2", author="bot", text="second")
    assert _stream(client, "garbage") == []
    assert _stream(client) == []


def test_stream_unknown_channel_is_404(client):
    assert client.get("/api/c/nope/stream").status_code == 404


def json_text(frame):
    return json.loads(frame["data"])


# 7. activity


def test_activity_lists_agent_posts_by_channel(client, store, tmp_path):
    ops_store = WebChatStore(tmp_path / "channels" / "ops")
    store.append(message_id="g-agent", author="bot", text="general agent")
    store.append(message_id="g-user", author=DEFAULT_AUTHOR, text="general user")
    ops_store.append(message_id="o-agent", author="bot", text="ops agent")
    ops_store.append(message_id="o-user", author=DEFAULT_AUTHOR, text="ops user")
    rows = client.get("/api/activity").json()
    assert {(r["slug"], r["text"]) for r in rows} == {("general", "general agent"), ("ops", "ops agent")}
    assert len(rows) == 2


def test_activity_limit_caps_rows(client, store, tmp_path):
    ops_store = WebChatStore(tmp_path / "channels" / "ops")
    store.append(message_id="g-agent", author="bot", text="a")
    ops_store.append(message_id="o-agent", author="bot", text="b")
    assert len(client.get("/api/activity?limit=1").json()) == 1


def test_activity_uses_latest_text_of_message(client, store):
    store.append(message_id="g1", author="bot", text="draft")
    store.append(message_id="g1", author="bot", text="final", kind="update")
    rows = client.get("/api/activity").json()
    assert [r["text"] for r in rows] == ["final"]


def test_stream_day_in_event_id_is_a_date(client, store):
    store.append(message_id="m1", author="bot", text="x")
    frames = _stream(client, f"{store.today().isoformat()}:0")
    day, _, offset = frames[0]["id"].partition(":")
    assert date.fromisoformat(day) == store.today()
    assert int(offset) > 0


# pages and metadata


def test_root_and_unknown_channel_page_redirect_to_default(client):
    for path in ("/", "/c/nope", "/c/nope/t/abc"):
        resp = client.get(path, follow_redirects=False)
        assert resp.status_code == 302
        assert resp.headers["location"].startswith("/c/general")


def test_channel_pages_are_html(client):
    for path in ("/c/ops", "/c/ops/t/x", "/c/ops/p/x", "/c/ops/bookmarks", "/activity"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]


def test_config_and_channels_describe_channels(client, files):
    cfg = client.get("/config").json()
    assert [c["slug"] for c in cfg["channels"]] == ["general", "ops"]
    assert cfg["default_channel"] == "general"
    assert cfg["max_upload_bytes"] == files.max_bytes
    assert cfg["push_enabled"] is False
    _post(client, "ops", "x")
    last = {c["slug"]: c["last_ts"] for c in client.get("/api/channels").json()}
    assert last["general"] is None
    assert last["ops"] is not None


def test_pwa_assets_are_served(client):
    assert client.get("/manifest.webmanifest").status_code == 200
    sw = client.get("/sw.js")
    assert sw.status_code == 200
    assert sw.headers["service-worker-allowed"] == "/"
    icon = client.get("/pwa/icon-192.png")
    assert icon.status_code == 200
    assert icon.headers["content-type"] == "image/png"
