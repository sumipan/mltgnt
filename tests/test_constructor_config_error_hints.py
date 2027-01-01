from __future__ import annotations

import pytest

from mltgnt.agent.persona_turn import PersonaTurnConfig, PersonaTurnHandler
from mltgnt.cli.main import main
from mltgnt.config import MemoryConfig
from mltgnt.exceptions import ConfigError
from mltgnt.scheduler import PersonaScheduler


def _hint(exc: ConfigError) -> str:
    assert exc.code == "CONFIG_INVALID"
    assert exc.hint
    return exc.hint


def test_scheduler_without_state_dir(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(None, jobs=[], timezone="UTC")
    assert "needs a state directory" in str(ei.value)
    assert "state_dir=" in _hint(ei.value)


def test_scheduler_without_schedule(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(None, state_dir=tmp_path, timezone="UTC")
    assert "needs a schedule" in str(ei.value)
    hint = _hint(ei.value)
    assert "yaml_path=" in hint and "jobs=" in hint


def test_scheduler_without_timezone(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(None, state_dir=tmp_path, jobs=[])
    assert "needs a time zone" in str(ei.value)
    assert "timezone=" in _hint(ei.value)


def test_scheduler_invalid_timezone(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(None, state_dir=tmp_path, jobs=[], timezone="No/Such_Zone")
    assert "invalid time zone" in str(ei.value)
    assert "UTC" in _hint(ei.value)


def test_scheduler_record_memory_without_memory_config(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(
            None, state_dir=tmp_path, jobs=[], timezone="UTC", record_memory=True
        )
    assert str(ei.value) == "record_memory requires memory_config"
    assert "memory_config=" in _hint(ei.value)


@pytest.mark.parametrize(
    "extra",
    [
        dict(append_memory_fn=lambda *a, **k: True),
        dict(append_memory_fn=None),
        "with-record-memory",
    ],
    ids=["callable", "none", "with-record-memory"],
)
def test_scheduler_append_memory_fn_removed(tmp_path, extra):
    if extra == "with-record-memory":
        extra = dict(
            record_memory=True,
            memory_config=MemoryConfig(chat_dir=tmp_path / "chat"),
            append_memory_fn=lambda *a, **k: True,
        )
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(None, state_dir=tmp_path, jobs=[], timezone="UTC", **extra)
    assert ei.value.code == "CONFIG_INVALID"
    assert "record_memory=True" in _hint(ei.value)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("notify_channel_resolver", "persona_channels"),
        ("declaration_context", "declaration_values"),
    ],
)
def test_scheduler_removed_function_arguments(tmp_path, name, expected):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(
            None, state_dir=tmp_path, jobs=[], timezone="UTC", **{name: lambda *a: None}
        )
    assert expected in _hint(ei.value)


def _turn_config(tmp_path, **kw):
    return PersonaTurnConfig(
        persona_dir=tmp_path, jobs_dir=tmp_path, exec_done_dir=tmp_path, **kw
    )


def test_persona_turn_none_given(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaTurnHandler(_turn_config(tmp_path))
    hint = _hint(ei.value)
    assert "persona=" in hint and "persona_by_space=" in hint
    assert "resolve_persona" not in hint


@pytest.mark.parametrize("value", [lambda *a: None, None], ids=["callable", "none"])
@pytest.mark.parametrize(
    "name, expected",
    [
        ("resolve_persona", ["PersonaTurnConfig(persona=", "persona_by_space="]),
        ("memory_dir", ["PersonaTurnConfig(memory=", "TurnInput(record=False)"]),
        ("episode_id", ["TurnInput(message_id="]),
        ("before_llm", ["before calling handle()", "TurnResult"]),
    ],
)
def test_persona_turn_removed_arguments(tmp_path, name, expected, value):
    with pytest.raises(ConfigError) as ei:
        PersonaTurnHandler(_turn_config(tmp_path, persona="p"), **{name: value})
    hint = _hint(ei.value)
    for text in expected:
        assert text in hint


@pytest.mark.parametrize("value", [lambda *a: None, None], ids=["callable", "none"])
@pytest.mark.parametrize(
    "name, expected",
    [
        ("default_slack_post_kwargs", "default_post_kwargs="),
        ("persona_post_kwargs_resolver", "persona_post_display=True"),
    ],
)
def test_scheduler_removed_arguments(tmp_path, name, expected, value):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(
            None, state_dir=tmp_path, jobs=[], timezone="UTC", **{name: value}
        )
    assert expected in _hint(ei.value)


def test_scheduler_actions_argument_removed(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaScheduler(
            None, state_dir=tmp_path, jobs=[], timezone="UTC", actions={"x": lambda job: None}
        )
    assert "action: skill" in _hint(ei.value)


def test_scheduler_register_action_removed(tmp_path):
    sched = PersonaScheduler(None, state_dir=tmp_path, jobs=[], timezone="UTC")
    with pytest.raises(ConfigError) as ei:
        sched.register_action("x", lambda job: None)
    hint = _hint(ei.value)
    assert "action: skill" in hint
    assert "actions=" not in hint
    assert "x" not in sched._actions


def test_cli_factory_wrong_type(tmp_path, monkeypatch, capsys):
    (tmp_path / "bad_factory_mod.py").write_text(
        "def make():\n    return object()\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(SystemExit) as ei:
        main(["schedule", "run-once", "x", "--scheduler", "bad_factory_mod:make"])
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith(
        "error[CONFIG_INVALID]: scheduler factory must return PersonaScheduler, got object"
    )
    _, _, hint = err.partition("\nhint: ")
    assert "PersonaScheduler" in hint


def test_persona_turn_enqueue_removed(tmp_path):
    with pytest.raises(ConfigError) as ei:
        PersonaTurnHandler(_turn_config(tmp_path, persona="p"), enqueue=lambda *a, **k: (True, ""))
    assert "mltgnt runs the turn job itself" in _hint(ei.value)


def test_default_turn_job_passes_permission_model_and_key(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mltgnt.agent import persona_turn

    calls = []

    def fake_run_job(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(outcome="ok", body="hi", code=None, detail=None)

    monkeypatch.setattr(persona_turn.ghdag_bridge, "run_job", fake_run_job)
    ok, text = persona_turn._run_turn_job(
        "prompt", "eng", "model-x", 12.0, "key-1", tmp_path / "jobs", tmp_path / "done",
        permission="perm",
    )
    assert (ok, text) == (True, "hi")
    args, kwargs = calls[0]
    assert args == (
        "prompt", "eng", "model-x", 12.0, "key-1", tmp_path / "jobs", tmp_path / "done"
    )
    assert kwargs == {"permission": "perm"}
