import pytest

from mltgnt.config import ConversationConfig
from mltgnt.conversation import (
    session_compact,
    session_store,
    thread_index,
    thread_persona_store,
    thread_queue,
)
from mltgnt.exceptions import ConfigError, EngineConfigError, NotConfiguredError
from mltgnt.persona.schema import SYSTEM_DEFAULT_ENGINE, system_default_engine


def test_set_default_engine_env_is_removed(monkeypatch):
    monkeypatch.setenv("MLTGNT_DEFAULT_ENGINE", "codex")
    with pytest.raises(EngineConfigError) as excinfo:
        system_default_engine()
    err = excinfo.value
    assert isinstance(err, ConfigError) and isinstance(err, ValueError)
    assert err.code == "ENV_REMOVED"
    assert "ops.engine" in err.hint


@pytest.mark.parametrize("value", [None, "", "  "])
def test_unset_or_blank_default_engine_env_returns_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("MLTGNT_DEFAULT_ENGINE", raising=False)
    else:
        monkeypatch.setenv("MLTGNT_DEFAULT_ENGINE", value)
    assert system_default_engine() == SYSTEM_DEFAULT_ENGINE


@pytest.mark.parametrize("call", [
    thread_persona_store.load,
    thread_persona_store.ttl_days,
    session_store.sessions_dir,
    lambda: session_store.latest_session("s:t"),
    lambda: thread_queue.read_state("s:t"),
    thread_index._thread_index_dir,
    thread_index._posts_dir,
    session_compact.audit_path,
])
def test_unconfigured_conversation_helpers_raise_not_configured(monkeypatch, call):
    monkeypatch.delenv("THREAD_PERSONA_TTL_DAYS", raising=False)
    for name in ("_active_config", "_store_path_override"):
        monkeypatch.setattr(thread_persona_store, name, None)
    for name in ("_active_config",):
        monkeypatch.setattr(session_store, name, None)
    for name in ("_active_config",):
        monkeypatch.setattr(thread_queue, name, None)
    monkeypatch.setattr(thread_index, "_active_config", None)
    monkeypatch.setattr(session_compact, "_active_config", None)
    with pytest.raises(ConfigError) as excinfo:
        call()
    err = excinfo.value
    assert isinstance(err, RuntimeError)
    assert err.code == "CONVERSATION_NOT_CONFIGURED"
    assert "mltgnt.conversation.configure(" in err.hint
    assert "configure_" not in err.hint


def test_make_llm_call_without_factory_raises_not_configured(monkeypatch):
    monkeypatch.setattr(session_compact, "_llm_factory", None)
    with pytest.raises(NotConfiguredError) as excinfo:
        session_compact._make_llm_call()
    err = excinfo.value
    assert isinstance(err, RuntimeError)
    assert err.code == "CONVERSATION_NOT_CONFIGURED"
    assert "configure_llm_factory" in err.hint
    assert "route=" in err.hint


def test_not_configured_is_caught_by_except_runtime_error(monkeypatch):
    monkeypatch.setattr(thread_index, "_active_config", None)
    monkeypatch.setattr(session_compact, "_llm_factory", None)
    for call in (thread_index._thread_index_dir, session_compact._make_llm_call):
        caught = None
        try:
            call()
        except RuntimeError as e:
            caught = e
        assert isinstance(caught, NotConfiguredError)


def test_thread_persona_ttl_days_env_removed(monkeypatch):
    monkeypatch.setenv("THREAD_PERSONA_TTL_DAYS", "30")
    with pytest.raises(ConfigError) as excinfo:
        thread_persona_store.ttl_days()
    err = excinfo.value
    assert err.code == "ENV_REMOVED"
    assert "THREAD_PERSONA_TTL_DAYS" in str(err) and "ConversationConfig.thread_persona_ttl_days" in err.hint


def test_thread_persona_ttl_days_from_config(monkeypatch, tmp_path):
    monkeypatch.delenv("THREAD_PERSONA_TTL_DAYS", raising=False)
    cfg = ConversationConfig(
        queue_dir=tmp_path / "q",
        sessions_dir=tmp_path / "s",
        ledger_dir=tmp_path / "l",
        thread_index_dir=tmp_path / "i",
        thread_persona_path=tmp_path / "p.jsonl",
        thread_persona_ttl_days=7,
    )
    monkeypatch.setattr(thread_persona_store, "_active_config", cfg)
    assert thread_persona_store.ttl_days() == 7


def _media_cases(tmp_path):
    from mltgnt.media.hub.config import HubMediaConfig
    from mltgnt.media.webchat.config import WebChatMediaConfig

    base = dict(
        state_dir=tmp_path / "state",
        pending_dir=tmp_path / "pending",
        events_dir=tmp_path / "events",
    )
    return {
        "hub_url": lambda: HubMediaConfig(
            **base, hub_url="ftp://x", host_id="h1", token_env="T", rooms=("r1",)
        ),
        "channel_slug": lambda: WebChatMediaConfig(
            **base, store_dir=tmp_path / "store", channel_slug="Bad Slug"
        ),
    }


@pytest.mark.parametrize(
    "field,message",
    [
        ("hub_url", "invalid hub_url: 'ftp://x'"),
        ("channel_slug", "channel_slug must match [a-z0-9-]+"),
    ],
)
def test_media_config_invalid_raises_media_config_error(tmp_path, field, message):
    from mltgnt.exceptions import MediaConfigError

    build = _media_cases(tmp_path)[field]
    with pytest.raises(MediaConfigError) as excinfo:
        build()
    err = excinfo.value
    assert isinstance(err, ConfigError) and isinstance(err, ValueError)
    assert err.code == "MEDIA_CONFIG_INVALID"
    assert err.code != "CONFIG_INVALID"
    assert field in err.hint
    assert str(err) == message


def test_media_config_error_caught_by_except_value_error(tmp_path):
    caught = False
    try:
        _media_cases(tmp_path)["hub_url"]()
    except ValueError:
        caught = True
    assert caught
