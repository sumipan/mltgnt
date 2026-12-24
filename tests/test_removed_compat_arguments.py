"""Removed compatibility arguments: signatures and behaviour."""
from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from mltgnt.conversation import session_store
from mltgnt.media.slack.client import SlackClient
from mltgnt.media.slack.config import SlackMediaConfig
from mltgnt.memory import search
from mltgnt.memory._sufficiency import SearchAction, SufficiencyResult


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(session_store, "_sessions_dir_override", tmp_path)
    return tmp_path


def _turns(cid):
    lines = session_store.session_path(cid).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_append_turn_signature():
    params = list(inspect.signature(session_store.append_turn).parameters)
    assert params == ["conversation_id", "role", "content", "persona_id"]


def test_append_turn_persona_stored_or_omitted(store):
    session_store.append_turn("s1:t1", "assistant", "x", "p1")
    session_store.append_turn("s1:t1", "user", "x")
    first, second = _turns("s1:t1")
    assert first["persona"] == "p1"
    assert "persona" not in second


@pytest.mark.parametrize("kwargs", [{"persona": "p1"}, {"raw_result_path": "r"}])
def test_append_turn_removed_keywords(store, kwargs):
    with pytest.raises(TypeError):
        session_store.append_turn("s1:t1", "user", "x", **kwargs)


class FakeWeb:
    def __init__(self):
        self.calls = []

    def chat_postMessage(self, **kwargs):
        self.calls.append(kwargs)
        return {"ts": "1.0", "channel": kwargs["channel"]}


def _slack_config(tmp_path):
    return SlackMediaConfig(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
    )


def test_slack_client_default_channel_removed(tmp_path):
    assert "default_channel" not in inspect.signature(SlackClient.__init__).parameters
    with pytest.raises(TypeError):
        SlackClient(FakeWeb(), _slack_config(tmp_path), default_channel="C0")


def test_slack_post_uses_given_channel(tmp_path):
    web = FakeWeb()
    SlackClient(web, _slack_config(tmp_path)).post("t", "C1")
    assert web.calls[0]["channel"] == "C1"


def test_rewritten_query_removed():
    result = SufficiencyResult(sufficient=False, action=SearchAction("memory", "q2"))
    assert not hasattr(result, "rewritten_query")


def _run_check(monkeypatch, reply):
    queries = []

    def fake_search(config, stem, query, *, max_entries):
        queries.append(query)
        return [SimpleNamespace(text=f"t-{query}", score=1.0)]

    monkeypatch.setattr(search, "_search_and_score", fake_search)
    monkeypatch.setattr(search, "read_memory_entries", lambda config, stem: [])
    config = SimpleNamespace(preferences_section_name="Preferences")
    search.read_memory_with_sufficiency_check(
        config, "p", "orig", max_bytes=1000, max_entries=5, llm_call=lambda prompt: reply
    )
    return queries


def test_sufficiency_follow_up_search(monkeypatch):
    assert _run_check(monkeypatch, "INSUFFICIENT\nMEMORY\nfollow up") == ["orig", "follow up"]


def test_sufficiency_sufficient_searches_once(monkeypatch):
    assert _run_check(monkeypatch, "SUFFICIENT") == ["orig"]
