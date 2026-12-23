import pytest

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
    session_store.sessions_dir,
    lambda: session_store.latest_session("s:t"),
    lambda: thread_queue.read_state("s:t"),
])
def test_unconfigured_conversation_helpers_raise_not_configured(monkeypatch, call):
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
