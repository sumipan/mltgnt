"""HTTP-level tests for the hub server routes and daily-file retention."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from mltgnt.media.hub.server import (  # noqa: E402
    create_app,
    load_server_config,
    purge_expired_daily_files,
)

ENV = {"HUB_TOKEN_ALPHA": "token-alpha", "HUB_TOKEN_BETA": "token-beta"}
ALPHA = {"Authorization": "Bearer token-alpha"}
BETA = {"Authorization": "Bearer token-beta"}
DAY1 = datetime(2026, 3, 10, 12, 0, 0)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: float) -> None:
        self.now = self.now + timedelta(**kwargs)


class Hub:
    def __init__(self, client: TestClient, clock: Clock, store_dir: Path) -> None:
        self.client = client
        self.clock = clock
        self.store_dir = store_dir

    def post(self, room: str, msg_id: str, text: str = "hello", host: str = "alpha", **extra: Any):
        body = {"id": msg_id, "room": room, "sender": {"host": host}, "text": text, **extra}
        return self.client.post(f"/rooms/{room}/messages", json=body, headers=ALPHA)

    def list(self, room: str, **params: Any):
        return self.client.get(f"/rooms/{room}/messages", params=params, headers=ALPHA)

    def stream(self, room: str, last_event_id: str | None = None) -> list[dict[str, Any]]:
        headers = dict(ALPHA)
        if last_event_id is not None:
            headers["Last-Event-ID"] = last_event_id
        with self.client.stream("GET", f"/rooms/{room}/stream", headers=headers) as resp:
            assert resp.status_code == 200
            text = "".join(resp.iter_text())
        events = []
        for block in text.split("\n\n"):
            fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
            if "data" in fields:
                events.append({"id": fields["id"], "data": json.loads(fields["data"])})
        return events


@pytest.fixture
def hub(tmp_path: Path) -> Hub:
    store_dir = tmp_path / "store"
    cfg_path = tmp_path / "hub.yml"
    cfg_path.write_text(
        "\n".join(
            [
                f"store_dir: {store_dir}",
                "ttl_days: 7",
                "rooms:",
                "  - general",
                "  - other",
                "  - {name: free, guard: false}",
                "  - {name: scratch, persist: false}",
                "token_env:",
                "  alpha: HUB_TOKEN_ALPHA",
                "  beta: HUB_TOKEN_BETA",
                "guard:",
                "  min_interval_sec: 0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    config = load_server_config(cfg_path, environ=ENV)
    clock = Clock(DAY1)
    app = create_app(config, environ=ENV, clock=clock, poll_interval_sec=0, stream_timeout_sec=0.05)
    return Hub(TestClient(app), clock, store_dir)


# 1. auth and routing


def test_missing_authorization_is_401(hub: Hub) -> None:
    assert hub.client.get("/rooms/general/messages").status_code == 401


def test_wrong_token_is_401(hub: Hub) -> None:
    resp = hub.client.get("/rooms/general/messages", headers={"Authorization": "Bearer nope"})
    assert resp.status_code == 401


def test_non_bearer_scheme_is_401(hub: Hub) -> None:
    resp = hub.client.get("/rooms/general/messages", headers={"Authorization": "Basic token-alpha"})
    assert resp.status_code == 401


def test_unknown_room_is_404_after_auth(hub: Hub) -> None:
    assert hub.client.get("/rooms/missing/messages", headers=ALPHA).status_code == 404
    assert hub.client.get("/rooms/missing/messages").status_code == 401


def test_sender_host_must_match_token(hub: Hub) -> None:
    resp = hub.post("general", "m1", host="beta")
    assert resp.status_code == 403
    assert hub.list("general").json()["messages"] == []


# 2. post then list


def test_post_then_list_and_after_cursor(hub: Hub) -> None:
    first = hub.post("general", "m1", "one")
    assert first.status_code == 201
    assert first.json()["id"] == "m1"
    listed = hub.list("general").json()
    assert [m["text"] for m in listed["messages"]] == ["one"]
    cursor = listed["cursor"]
    day, _, offset = cursor.rpartition(":")
    assert day == "2026-03-10"
    assert offset.isdigit()

    hub.clock.advance(seconds=10)
    assert hub.post("general", "m2", "two").status_code == 201
    after = hub.list("general", after=cursor).json()
    assert [m["text"] for m in after["messages"]] == ["two"]
    assert (hub.store_dir / "general" / "2026-03-10.jsonl").is_file()


def test_list_after_last_cursor_is_empty(hub: Hub) -> None:
    hub.post("general", "m1")
    cursor = hub.list("general").json()["cursor"]
    again = hub.list("general", after=cursor).json()
    assert again["messages"] == []


# 3. patch


def test_patch_update_changes_listed_text(hub: Hub) -> None:
    hub.post("general", "m1", "before")
    resp = hub.client.patch(
        "/rooms/general/messages/m1", json={"kind": "update", "text": "after"}, headers=ALPHA
    )
    assert resp.status_code == 200
    assert resp.json()["id"] == "m1"
    rows = hub.list("general").json()["messages"]
    assert any(r.get("text") == "after" for r in rows)


def test_patch_status_is_accepted(hub: Hub) -> None:
    hub.post("general", "m1")
    resp = hub.client.patch(
        "/rooms/general/messages/m1", json={"kind": "status", "status": "done"}, headers=ALPHA
    )
    assert resp.status_code == 200


def test_patch_unknown_id_is_404(hub: Hub) -> None:
    resp = hub.client.patch(
        "/rooms/general/messages/ghost", json={"kind": "update", "text": "x"}, headers=ALPHA
    )
    assert resp.status_code == 404


def test_patch_by_other_host_is_403(hub: Hub) -> None:
    hub.post("general", "m1", "mine")
    resp = hub.client.patch(
        "/rooms/general/messages/m1", json={"kind": "update", "text": "x"}, headers=BETA
    )
    assert resp.status_code == 403


def test_patch_invalid_revision_is_422(hub: Hub) -> None:
    hub.post("general", "m1")
    resp = hub.client.patch("/rooms/general/messages/m1", json={"kind": "bogus"}, headers=ALPHA)
    assert resp.status_code == 422


# 4. stream


def test_stream_yields_only_events_after_cursor(hub: Hub) -> None:
    hub.post("general", "m1", "one")
    cursor = hub.list("general").json()["cursor"]
    hub.clock.advance(seconds=10)
    hub.post("general", "m2", "two")
    events = hub.stream("general", last_event_id=cursor)
    assert [e["data"]["text"] for e in events] == ["two"]


def test_stream_continues_into_next_day_file(hub: Hub) -> None:
    hub.post("general", "m1", "one")
    cursor = hub.list("general").json()["cursor"]
    hub.clock.advance(days=1)
    hub.post("general", "m2", "two")
    hub.clock.advance(seconds=10)
    hub.post("general", "m3", "three")
    events = hub.stream("general", last_event_id=cursor)
    assert [e["data"]["text"] for e in events] == ["two", "three"]
    assert events[0]["id"].startswith("2026-03-11:")
    assert (hub.store_dir / "general" / "2026-03-11.jsonl").is_file()


def test_list_crosses_into_next_day(hub: Hub) -> None:
    hub.post("general", "m1", "one")
    cursor = hub.list("general").json()["cursor"]
    hub.clock.advance(days=1)
    hub.post("general", "m2", "two")
    after = hub.list("general", after=cursor).json()
    assert [m["text"] for m in after["messages"]] == ["two"]
    assert after["cursor"].startswith("2026-03-11:")


def test_stream_without_cursor_starts_at_end(hub: Hub) -> None:
    hub.post("general", "m1", "old")
    assert hub.stream("general") == []


# 5. memory room


def test_memory_room_pages_without_gaps_or_repeats(hub: Hub) -> None:
    for i in range(5):
        hub.clock.advance(seconds=1)
        assert hub.post("scratch", f"s{i}", f"t{i}").status_code == 201
    seen: list[str] = []
    cursor: str | None = None
    for _ in range(10):
        params: dict[str, Any] = {"limit": 2}
        if cursor is not None:
            params["after"] = cursor
        page = hub.list("scratch", **params).json()
        if not page["messages"]:
            break
        seen.extend(m["text"] for m in page["messages"])
        cursor = page["cursor"]
    assert seen == [f"t{i}" for i in range(5)]
    assert not (hub.store_dir / "scratch").exists()


def test_memory_room_stream_after_cursor(hub: Hub) -> None:
    hub.post("scratch", "s0", "zero")
    cursor = hub.list("scratch", limit=1).json()["cursor"]
    hub.clock.advance(seconds=1)
    hub.post("scratch", "s1", "one")
    events = hub.stream("scratch", last_event_id=cursor)
    assert [e["data"]["text"] for e in events] == ["one"]
    assert hub.stream("scratch") == []


# 6. retention


def test_purge_removes_only_expired_daily_files(tmp_path: Path) -> None:
    room_dir = tmp_path / "room"
    room_dir.mkdir()
    today = date(2026, 3, 10)
    names = {
        "old": "2026-03-02.jsonl",
        "cutoff": "2026-03-03.jsonl",
        "new": "2026-03-09.jsonl",
        "notes": "notes.jsonl",
        "txt": "2026-01-01.txt",
    }
    for name in names.values():
        (room_dir / name).write_text("{}\n", encoding="utf-8")
    purge_expired_daily_files(room_dir, ttl_days=7, today=today)
    remaining = {p.name for p in room_dir.iterdir()}
    assert names["old"] not in remaining
    assert remaining == {names["cutoff"], names["new"], names["notes"], names["txt"]}


def test_purge_missing_dir_is_noop(tmp_path: Path) -> None:
    purge_expired_daily_files(tmp_path / "absent", ttl_days=7, today=date(2026, 3, 10))


def test_post_purges_expired_files(hub: Hub) -> None:
    room_dir = hub.store_dir / "general"
    stale = room_dir / "2026-01-01.jsonl"
    stale.write_text("", encoding="utf-8")
    assert hub.post("general", "m1").status_code == 201
    assert not stale.exists()


# 7. validation


@pytest.mark.parametrize("room", ["general", "scratch"])
def test_malformed_after_cursor_is_422(hub: Hub, room: str) -> None:
    assert hub.list(room, after="not-a-cursor").status_code == 422


@pytest.mark.parametrize("room", ["general", "scratch"])
def test_malformed_last_event_id_is_422(hub: Hub, room: str) -> None:
    headers = {**ALPHA, "Last-Event-ID": "garbage"}
    assert hub.client.get(f"/rooms/{room}/stream", headers=headers).status_code == 422


def test_post_body_must_be_json_object(hub: Hub) -> None:
    url = "/rooms/general/messages"
    headers = {**ALPHA, "Content-Type": "application/json"}
    assert hub.client.post(url, content=b"not json", headers=headers).status_code == 422
    assert hub.client.post(url, content=b"[1]", headers=headers).status_code == 422


def test_patch_body_must_be_json_object(hub: Hub) -> None:
    hub.post("general", "m1")
    url = "/rooms/general/messages/m1"
    headers = {**ALPHA, "Content-Type": "application/json"}
    assert hub.client.patch(url, content=b"not json", headers=headers).status_code == 422
    assert hub.client.patch(url, content=b'"x"', headers=headers).status_code == 422


def test_post_room_mismatch_is_422(hub: Hub) -> None:
    body = {"id": "m1", "room": "other", "sender": {"host": "alpha"}, "text": "x"}
    resp = hub.client.post("/rooms/general/messages", json=body, headers=ALPHA)
    assert resp.status_code == 422


@pytest.mark.parametrize("limit", [0, 1001])
def test_limit_out_of_range_is_422(hub: Hub, limit: int) -> None:
    assert hub.list("general", limit=limit).status_code == 422


# other routes


def test_health_lists_rooms(hub: Hub) -> None:
    body = hub.client.get("/health").json()
    assert set(body["rooms"]) == {"general", "other", "free", "scratch"}


def test_resend_identical_is_200_and_conflict_is_409(hub: Hub) -> None:
    assert hub.post("general", "m1", "same").status_code == 201
    assert hub.post("general", "m1", "same").status_code == 200
    resp = hub.post("general", "m1", "different")
    assert resp.status_code == 409
    assert resp.json()["detail"] == "id_conflict"
    assert len(hub.list("general").json()["messages"]) == 1


def test_guard_refuses_excess_hop(hub: Hub) -> None:
    resp = hub.post("general", "m1", hop=99)
    assert resp.status_code == 409
    assert resp.json()["detail"]["reason"] == "hop_exceeded"
    assert hub.post("free", "m2", hop=99).status_code == 201


def test_guard_context_and_thread(hub: Hub) -> None:
    hub.post("general", "root", "root text")
    hub.clock.advance(seconds=1)
    hub.post("general", "reply", "reply text", thread="root")
    ctx = hub.client.get("/rooms/general/guard-context", params={"thread": "root"}, headers=ALPHA).json()
    assert ctx["room_today_count"] == 2
    assert "reply text" in [r["text"] for r in ctx["thread_rows"]]
    thread = hub.client.get("/rooms/general/threads/root", headers=ALPHA).json()
    assert "reply text" in [r["text"] for r in thread]
    free = hub.client.get("/rooms/free/guard-context", headers=ALPHA).json()
    assert free == {"thread_rows": [], "room_today_count": 0}


def test_create_app_rejects_duplicate_tokens(tmp_path: Path) -> None:
    from mltgnt.exceptions import ConfigError
    from mltgnt.media.hub.server import HubServerConfig

    config = HubServerConfig(
        store_dir=tmp_path / "s", rooms=("general",), token_env={"hosta": "V1", "hostb": "V2"}
    )
    with pytest.raises(ConfigError) as exc_info:
        create_app(config, environ={"V1": "same-secret", "V2": "same-secret"})
    assert "hosta" in str(exc_info.value) and "hostb" in str(exc_info.value)
    assert "same-secret" not in str(exc_info.value)


def test_hub_client_resend_after_lost_response_stores_once(hub: Hub, tmp_path: Path) -> None:
    from mltgnt.interfaces.hub import HubMessage
    from mltgnt.media.hub.client import HubClient
    from mltgnt.media.hub.config import HubMediaConfig

    class AppTransport:
        def __init__(self) -> None:
            self.drop_next = True

        def send(self, message: HubMessage) -> str | None:
            resp = hub.client.post(
                f"/rooms/{message.room}/messages", json=message.to_post_body(), headers=ALPHA
            )
            if resp.status_code not in (200, 201):
                return None
            if self.drop_next:
                self.drop_next = False
                return None
            return resp.json()["id"]

        def revise(self, *a: Any, **k: Any) -> bool:
            return False

        def poll(self, room: str, after: Any, *, limit: int = 100) -> Any:
            return [], None

        def guard_context(self, room: str, thread: Any) -> Any:
            return [], 0

    cfg = HubMediaConfig(
        state_dir=tmp_path / "st",
        pending_dir=tmp_path / "pe",
        events_dir=tmp_path / "ev",
        hub_url="http://hub.invalid",
        host_id="alpha",
        token_env="X",
        rooms=("general",),
    )
    client = HubClient(cfg, persona=None, transport=AppTransport())
    space = f"{cfg.space_prefix}general"
    assert client.post("lost", space) is None
    assert client.post("other", space) is not None
    assert client.post("lost", space) is not None
    texts = [m["text"] for m in hub.list("general").json()["messages"]]
    assert texts.count("lost") == 1
    assert texts.count("other") == 1
