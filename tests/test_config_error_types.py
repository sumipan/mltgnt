import pytest

from mltgnt.config import ConversationConfig
from mltgnt.conversation import session_store, thread_persona_store, thread_queue
from mltgnt.exceptions import ConfigError, EngineConfigError
from mltgnt.persona.schema import VALID_ENGINES, system_default_engine


def test_invalid_default_engine_is_config_error(monkeypatch):
    monkeypatch.setenv("MLTGNT_DEFAULT_ENGINE", "no-such-engine")
    with pytest.raises(EngineConfigError) as excinfo:
        system_default_engine()
    err = excinfo.value
    assert isinstance(err, ConfigError) and isinstance(err, ValueError)
    assert err.code == "DEFAULT_ENGINE_INVALID"
    assert all(name in err.hint for name in VALID_ENGINES)


@pytest.mark.parametrize("call", [
    thread_persona_store.load,
    thread_persona_store.ttl_days,
    session_store.sessions_dir,
    lambda: session_store.latest_session("s:t"),
    lambda: thread_queue.read_state("s:t"),
])
def test_unconfigured_conversation_helpers_raise_not_configured(monkeypatch, call):
    monkeypatch.delenv("THREAD_PERSONA_TTL_DAYS", raising=False)
    for name in ("_active_config", "_store_path_override"):
        monkeypatch.setattr(thread_persona_store, name, None)
    for name in ("_active_config", "_sessions_dir_override", "_ledger_dir_override"):
        monkeypatch.setattr(session_store, name, None)
    for name in ("_active_config", "THREAD_QUEUE_DIR"):
        monkeypatch.setattr(thread_queue, name, None)
    with pytest.raises(ConfigError) as excinfo:
        call()
    err = excinfo.value
    assert isinstance(err, RuntimeError)
    assert err.code == "CONVERSATION_NOT_CONFIGURED"
    assert "mltgnt.conversation.configure(" in err.hint


def test_thread_persona_ttl_days_env_removed(monkeypatch):
    monkeypatch.setenv("THREAD_PERSONA_TTL_DAYS", "30")
    with pytest.raises(ConfigError) as excinfo:
        thread_persona_store.ttl_days()
    err = excinfo.value
    assert err.code == "ENV_REMOVED"
    assert "THREAD_PERSONA_TTL_DAYS" in str(err)
    assert "ConversationConfig.thread_persona_ttl_days" in err.hint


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
