"""
tests/test_config.py — unit tests for mltgnt.config (AC-2)

Design: Issue #118 §7 AC-2
"""
from __future__ import annotations

from pathlib import Path

import pytest


def test_memory_config_instantiation():
    """MemoryConfig instantiates without host-specific constants."""
    from mltgnt.config import MemoryConfig
    config = MemoryConfig(chat_dir=Path("/tmp/chat"), chat_memory_dir=Path("/tmp/chat/memory"))
    assert config.chat_dir == Path("/tmp/chat")
    assert config.chat_memory_dir == Path("/tmp/chat/memory")
    assert config.inject_max_bytes == 10_240
    assert config.inject_max_entries == 12
    assert config.preferences_max_bytes == 5_120
    assert config.lock_timeout_sec == 30.0


def test_scheduler_config_instantiation():
    """SchedulerConfig instantiates without host-specific constants."""
    from mltgnt.config import SchedulerConfig
    config = SchedulerConfig(schedule_yaml=Path("/tmp/schedule.yaml"), state_dir=Path("/tmp/state"))
    assert config.schedule_yaml == Path("/tmp/schedule.yaml")
    assert config.state_dir == Path("/tmp/state")
    assert config.timezone == "Asia/Tokyo"
    assert config.salt == ""


def test_memory_config_frozen():
    """MemoryConfig is frozen=True (immutable)."""
    from mltgnt.config import MemoryConfig
    config = MemoryConfig(chat_dir=Path("/tmp/chat"), chat_memory_dir=Path("/tmp/chat/memory"))
    with pytest.raises((AttributeError, TypeError)):
        config.inject_max_bytes = 999  # type: ignore[misc]


def test_scheduler_config_custom_values():
    """SchedulerConfig custom values are applied correctly."""
    from mltgnt.config import SchedulerConfig
    config = SchedulerConfig(
        schedule_yaml=Path("/tmp/sched.yaml"),
        state_dir=Path("/tmp/state"),
        timezone="UTC",
        salt="my_salt",
    )
    assert config.timezone == "UTC"
    assert config.salt == "my_salt"


def test_import_without_tools_dependency():
    """from mltgnt.config import succeeds without depending on tools/."""
    from mltgnt.config import MemoryConfig, SchedulerConfig
    mc = MemoryConfig(chat_dir=Path("/a"), chat_memory_dir=Path("/b"))
    sc = SchedulerConfig(schedule_yaml=Path("/c"), state_dir=Path("/d"))
    assert mc is not None
    assert sc is not None


# ---------------------------------------------------------------------------
# LanguagePack tests (Issue #3382)
# ---------------------------------------------------------------------------


@pytest.fixture
def restore_language_pack():
    """Reset the global language pack to EN after the test."""
    from mltgnt.config.language import EN, set_language_pack

    yield
    set_language_pack(EN)


def test_language_pack_importable():
    """LanguagePack and EN constant can be imported from mltgnt.config."""
    from mltgnt.config import LanguagePack
    from mltgnt.config.language import EN
    assert isinstance(EN, LanguagePack)


def test_language_pack_frozen():
    """LanguagePack instances are immutable."""
    from mltgnt.config.language import EN
    with pytest.raises((AttributeError, TypeError)):
        EN.work_request_markers = ()  # type: ignore[misc]


def test_get_language_pack_defaults_to_en():
    """get_language_pack returns EN before set_language_pack is called."""
    from mltgnt.config.language import EN, get_language_pack
    assert get_language_pack() is EN


def test_set_language_pack_replaces_current(restore_language_pack):
    """A custom ASCII pack passed to set_language_pack is returned by get_language_pack."""
    from dataclasses import replace

    from mltgnt.config.language import EN, get_language_pack, set_language_pack

    custom = replace(EN, cancel_words=frozenset({"abort"}))
    set_language_pack(custom)
    assert get_language_pack() is custom


def test_set_language_pack_rejects_non_pack(restore_language_pack):
    """set_language_pack raises TypeError for non-LanguagePack values."""
    from mltgnt.config.language import set_language_pack
    with pytest.raises(TypeError):
        set_language_pack("en")  # type: ignore[arg-type]




def test_default_composite_header_avoids_ongoing_work_wording():
    from mltgnt.config import LanguagePack
    from mltgnt.config.language import EN

    forbidden = ("while", "processing", "working", "still")
    field_default = LanguagePack.__dataclass_fields__["composite_header"].default
    for text in (field_default, EN.composite_header):
        lowered = text.lower()
        for word in forbidden:
            assert word not in lowered, f"{word!r} found in {text!r}"
    assert field_default == EN.composite_header



def test_has_work_request_default_pack(restore_language_pack):
    """AC-1: Omitted pack resolves at call time, so a set pack takes effect."""
    from dataclasses import replace

    from mltgnt.agent.deterministic_gate import has_work_request
    from mltgnt.config.language import EN, set_language_pack

    set_language_pack(replace(EN, work_request_markers=("kindly",)))
    assert has_work_request("kindly review") is True
    assert has_work_request("hello world") is False


def test_persona_config_has_exclude_stems():
    """AC-4: PersonaConfig accepts exclude_stems field."""
    from mltgnt.config import PersonaConfig
    sample_stem = "sample-persona"
    pc = PersonaConfig(exclude_stems=frozenset({sample_stem}))
    assert pc.exclude_stems == frozenset({sample_stem})
    pc_default = PersonaConfig()
    assert pc_default.exclude_stems == frozenset()



def test_list_personas_exclude_stems_arg(tmp_path):
    """AC-4: list_personas with exclude_stems=frozenset() returns all personas."""
    from mltgnt.persona.registry import list_personas
    sample_stem = "sample-persona"
    (tmp_path / "alice.md").write_text("# alice\n")
    (tmp_path / f"{sample_stem}.md").write_text("# sample\n")
    all_stems = list_personas(tmp_path, exclude_stems=frozenset())
    assert sample_stem in all_stems
    assert "alice" in all_stems


def test_list_personas_exclude_stems_filters(tmp_path):
    """list_personas with exclude_stems filters out specified stems."""
    from mltgnt.persona.registry import list_personas
    (tmp_path / "alice.md").write_text("# alice\n")
    (tmp_path / "bob.md").write_text("# bob\n")
    result = list_personas(tmp_path, exclude_stems=frozenset({"bob"}))
    assert "alice" in result
    assert "bob" not in result



def test_memory_config_dream_engine_and_model_defaults():
    """MemoryConfig defaults: dream_engine and dream_model are empty."""
    from mltgnt.config import MemoryConfig
    config = MemoryConfig(chat_dir=Path("/tmp/chat"))
    assert config.dream_engine == ""
    assert config.dream_model == ""


@pytest.fixture
def restore_skill_config():
    from mltgnt.config import get_skill_config, set_skill_config

    saved = get_skill_config()
    yield
    set_skill_config(saved)


def test_skill_config_default():
    """SkillConfig defaults to an empty passthrough_env; get before set returns the default."""
    from mltgnt.config import SkillConfig, get_skill_config

    assert SkillConfig().passthrough_env == ()
    assert get_skill_config() == SkillConfig()


def test_skill_config_normalizes_iterable_to_tuple():
    from mltgnt.config import SkillConfig

    assert SkillConfig(passthrough_env=["A", "B"]).passthrough_env == ("A", "B")


def test_skill_config_rejects_str():
    from mltgnt.config import SkillConfig

    with pytest.raises(TypeError):
        SkillConfig(passthrough_env="DATA_ROOT")  # type: ignore[arg-type]


def test_skill_config_set_and_get(restore_skill_config):
    from mltgnt.config import SkillConfig, get_skill_config, set_skill_config

    config = SkillConfig(passthrough_env=("DATA_ROOT",))
    set_skill_config(config)
    assert get_skill_config() is config


def test_skill_config_capability_tools_defaults_empty():
    """Issue #10115 AC1."""
    from mltgnt.config import SkillConfig

    assert SkillConfig().capability_tools == {}
    assert SkillConfig(
        capability_tools={"slack": ("mcp__claude_ai_Slack__slack_read_thread",)}
    ).capability_tools == {"slack": ("mcp__claude_ai_Slack__slack_read_thread",)}


@pytest.mark.parametrize(
    ("capability_tools", "match"),
    [
        pytest.param(
            {"": ("mcp__srv__tool",)},
            "''",
            id="empty-key",
        ),
        pytest.param(
            {"slack": ("Bash(ls:*)",)},
            "Bash",
            id="bash-tool",
        ),
        pytest.param(
            {"slack": ("Read",)},
            "Read",
            id="non-mcp-tool",
        ),
        pytest.param(
            {"slack": ("mcp__x",)},
            "mcp__x",
            id="single-separator",
        ),
        pytest.param(
            {"slack": ("",)},
            "''",
            id="empty-tool-name",
        ),
    ],
)
def test_skill_config_rejects_invalid_capability_tools(capability_tools, match):
    """Issue #10115 AC2."""
    from mltgnt.config import SkillConfig
    from mltgnt.exceptions import ConfigError

    with pytest.raises(ConfigError) as exc_info:
        SkillConfig(capability_tools=capability_tools)
    assert exc_info.value.code == "SKILL_CAPABILITY_TOOLS_INVALID"
    assert match in str(exc_info.value)


# ---------------------------------------------------------------------------
# HostRoots (Issue #10102)
# ---------------------------------------------------------------------------


@pytest.fixture
def restore_host_roots(monkeypatch):
    import mltgnt.config as config_module

    monkeypatch.setattr(config_module, "_host_roots", None, raising=False)
    yield
    monkeypatch.setattr(config_module, "_host_roots", None, raising=False)


def _valid_host_roots(tmp_path: Path):
    from mltgnt.config import HostRoots

    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    return HostRoots(notes=notes, host=host)


@pytest.mark.parametrize(
    ("notes_rel", "host_rel"),
    [
        pytest.param("missing-notes", "host", id="notes-missing"),
        pytest.param("notes", "missing-host", id="host-missing"),
        pytest.param("notes.txt", "host", id="notes-not-directory"),
        pytest.param("notes", "host.txt", id="host-not-directory"),
    ],
)
def test_host_roots_rejects_missing_or_non_directory(
    tmp_path: Path, notes_rel: str, host_rel: str, restore_host_roots
):
    """Issue #10102 AC1."""
    from mltgnt.config import HostRoots
    from mltgnt.exceptions import ConfigError

    (tmp_path / "host").mkdir()
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    (tmp_path / "host.txt").write_text("x")

    with pytest.raises(ConfigError) as exc_info:
        HostRoots(notes=tmp_path / notes_rel, host=tmp_path / host_rel)
    assert exc_info.value.code == "HOST_ROOTS_INVALID"


def test_host_roots_rejects_same_resolved_path(tmp_path: Path, restore_host_roots):
    """Issue #10102 AC1: symlinked roots resolving to the same directory."""
    from mltgnt.config import HostRoots
    from mltgnt.exceptions import ConfigError

    target = tmp_path / "same"
    target.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(target, target_is_directory=True)

    with pytest.raises(ConfigError) as exc_info:
        HostRoots(notes=target, host=link)
    assert exc_info.value.code == "HOST_ROOTS_INVALID"


def test_host_roots_rejects_host_nested_inside_notes(
    tmp_path: Path, restore_host_roots
):
    """Issue #10102 AC1."""
    from mltgnt.config import HostRoots
    from mltgnt.exceptions import ConfigError

    notes = tmp_path / "notes"
    host = notes / "nested" / "host"
    notes.mkdir()
    host.mkdir(parents=True)

    with pytest.raises(ConfigError) as exc_info:
        HostRoots(notes=notes, host=host)
    assert exc_info.value.code == "HOST_ROOTS_INVALID"


def test_host_roots_rejects_notes_nested_inside_host(
    tmp_path: Path, restore_host_roots
):
    """Issue #10102 AC1."""
    from mltgnt.config import HostRoots
    from mltgnt.exceptions import ConfigError

    host = tmp_path / "host"
    notes = host / "nested" / "notes"
    host.mkdir()
    notes.mkdir(parents=True)

    with pytest.raises(ConfigError) as exc_info:
        HostRoots(notes=notes, host=host)
    assert exc_info.value.code == "HOST_ROOTS_INVALID"


def test_set_host_roots_idempotent_and_rejects_conflicting_second_set(
    tmp_path: Path, restore_host_roots
):
    """Issue #10102 AC2."""
    from mltgnt.config import HostRoots, get_host_roots, set_host_roots
    from mltgnt.exceptions import ConfigError

    first = _valid_host_roots(tmp_path)
    other_host = tmp_path / "other-host"
    other_host.mkdir()
    second = HostRoots(notes=first.notes, host=other_host)

    set_host_roots(first)
    set_host_roots(first)
    assert get_host_roots() is first

    with pytest.raises(ConfigError) as exc_info:
        set_host_roots(second)
    assert exc_info.value.code == "HOST_ROOTS_ALREADY_SET"
    assert get_host_roots() is first
