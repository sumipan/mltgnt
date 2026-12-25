"""ConfigError raised by mltgnt.config carries a hint with a correct example."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

import mltgnt.config
from mltgnt.config import HostRoots, NotesCommitConfig, SkillConfig, set_host_roots
from mltgnt.exceptions import ConfigError


def _conflict(tmp_path: Path) -> None:
    SkillConfig(requires_skip_message=lambda name, missing: None, notify_requires_skip=False)


def _capability(tmp_path: Path) -> None:
    SkillConfig(capability_tools={"search": ("not-mcp",)})


def _named(tmp_path: Path) -> None:
    SkillConfig(named_commands={"Bad_Name": ("x",)})


def _notes(tmp_path: Path) -> None:
    NotesCommitConfig(subject_prefix="  ")


def _roots_invalid(tmp_path: Path) -> None:
    HostRoots(notes=tmp_path / "missing", host=tmp_path / "missing2")


def _roots_already_set(tmp_path: Path) -> None:
    dirs = [tmp_path / n for n in ("a", "b", "c", "d")]
    for d in dirs:
        d.mkdir()
    set_host_roots(HostRoots(notes=dirs[0], host=dirs[1]))
    set_host_roots(HostRoots(notes=dirs[2], host=dirs[3]))


CASES: list[tuple[str, Callable[[Path], None], tuple[str, ...]]] = [
    ("SKILL_REQUIRES_SKIP_CONFLICT", _conflict, ("notify_requires_skip",)),
    ("SKILL_CAPABILITY_TOOLS_INVALID", _capability, ("mcp__",)),
    ("SKILL_NAMED_COMMANDS_INVALID", _named, ("list-items", "lowercase")),
    ("NOTES_COMMIT_CONFIG_INVALID", _notes, ("pre_commit",)),
    ("HOST_ROOTS_INVALID", _roots_invalid, ("HostRoots(",)),
    ("HOST_ROOTS_ALREADY_SET", _roots_already_set, ("get_host_roots()",)),
]


@pytest.mark.parametrize(("code", "trigger", "texts"), CASES, ids=[c[0] for c in CASES])
def test_config_error_has_hint(
    code: str,
    trigger: Callable[[Path], None],
    texts: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    with pytest.raises(ConfigError) as info:
        trigger(tmp_path)
    err = info.value
    assert err.code == code
    assert err.hint
    for text in texts:
        assert text in err.hint
