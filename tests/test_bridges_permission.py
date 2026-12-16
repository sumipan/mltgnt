"""Tests for assembled persona permissions (Issue #10078 W3, Issue #10104)."""
from __future__ import annotations

from pathlib import Path

import pytest

from ghdag.llm import Permission

from mltgnt.bridges.permission import persona_permission
from mltgnt.exceptions import MltgntError
from mltgnt.skill.loader import build_meta


def _skill_with_commands(
    tmp_path: Path,
    name: str,
    commands: list[dict],
) -> dict[str, object]:
    skill_dir = tmp_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    script = skill_dir / "scripts" / "run.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("# stub\n", encoding="utf-8")
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: desc\n---\n\n",
        encoding="utf-8",
    )
    meta = build_meta(
        {"name": name, "description": "desc", "commands": commands},
        skill_md,
    )
    return {name: meta}


_FILE_OP_DEFAULT_TOOLS = frozenset(
    {
        "Read",
        "Edit",
        "Write",
        "Glob",
        "Grep",
        "LS",
        "Skill",
        "Bash(ls:*)",
        "Bash(cat:*)",
        "Bash(head:*)",
        "Bash(tail:*)",
        "Bash(wc:*)",
        "Bash(find:*)",
        "Bash(grep:*)",
        "Bash(date:*)",
        "Bash(mkdir:*)",
        "Bash(touch:*)",
        "Bash(cp:*)",
        "Bash(mv:*)",
        "Bash(rm:*)",
        "Bash(rmdir:*)",
        "Bash(git:*)",
    }
)


class TestPersonaPermission:
    """Issue #10104 AC12–AC15."""

    def test_default_allowed_tools_are_file_ops_only(self) -> None:
        """Issue #10114 AC1."""
        allowed = tuple(persona_permission("claude", {}, None).allowed_tools)
        assert frozenset(allowed) == _FILE_OP_DEFAULT_TOOLS
        assert len(allowed) == 22

    def test_declared_bare_command_is_allowed_only_when_declared(
        self, tmp_path: Path
    ) -> None:
        """Issue #10114 AC2."""
        skills = _skill_with_commands(
            tmp_path,
            "example",
            [{"name": "example-cmd", "run": ["example-cmd"]}],
        )
        with_persona = persona_permission("claude", skills, persona_skills=["example"])
        without_persona = persona_permission("claude", skills, persona_skills=[])
        assert "Bash(example-cmd:*)" in with_persona.allowed_tools
        assert "Bash(example-cmd:*)" not in without_persona.allowed_tools

    def test_includes_default_file_tools_and_disallows_risky_tools(
        self, tmp_path: Path
    ) -> None:
        skills = _skill_with_commands(
            tmp_path,
            "alpha",
            [{"name": "alpha-cmd", "run": ["python3", "scripts/run.py"]}],
        )
        perm = persona_permission("claude", skills, persona_skills=["alpha"])

        assert perm.permission_mode == "default"
        assert "Read" in perm.allowed_tools
        assert "Bash(git:*)" in perm.allowed_tools
        script = (tmp_path / "alpha" / "scripts" / "run.py").resolve()
        assert f"Bash(python3 {script}:*)" in perm.allowed_tools
        assert perm.disallowed_tools == (
            "Task",
            "Agent",
            "WebFetch",
            "WebSearch",
            "NotebookEdit",
        )

    def test_persona_skills_filters_declared_commands(self, tmp_path: Path) -> None:
        alpha = _skill_with_commands(
            tmp_path,
            "alpha",
            [{"name": "alpha-cmd", "run": ["python3", "scripts/run.py"]}],
        )
        beta = _skill_with_commands(
            tmp_path,
            "beta",
            [{"name": "beta-cmd", "run": ["python3", "scripts/run.py"]}],
        )
        skills = {**alpha, **beta}
        perm = persona_permission("claude", skills, persona_skills=["alpha"])
        allowed = perm.allowed_tools
        alpha_script = (tmp_path / "alpha" / "scripts" / "run.py").resolve()
        beta_script = (tmp_path / "beta" / "scripts" / "run.py").resolve()
        assert f"Bash(python3 {alpha_script}:*)" in allowed
        assert f"Bash(python3 {beta_script}:*)" not in allowed

    def test_skills_without_commands_contribute_no_extra_bash(self, tmp_path: Path) -> None:
        plain_dir = tmp_path / "plain"
        plain_dir.mkdir()
        plain_md = plain_dir / "SKILL.md"
        plain_md.write_text("---\nname: plain\ndescription: d\n---\n\n", encoding="utf-8")
        plain = build_meta({"name": "plain", "description": "d"}, plain_md)
        with_cmd = _skill_with_commands(
            tmp_path,
            "with-cmd",
            [{"name": "only", "run": ["python3", "scripts/run.py"]}],
        )
        skills = {"plain": plain, **with_cmd}
        perm = persona_permission("claude", skills, persona_skills=None)
        script = (tmp_path / "with-cmd" / "scripts" / "run.py").resolve()
        bash_tools = [t for t in perm.allowed_tools if t.startswith("Bash(python3")]
        assert bash_tools == [f"Bash(python3 {script}:*)"]

    def test_subcommands_expand_to_separate_bash_patterns(self, tmp_path: Path) -> None:
        skills = _skill_with_commands(
            tmp_path,
            "win-tidy",
            [
                {
                    "name": "win-tidy",
                    "run": ["python3", "scripts/run.py"],
                    "subcommands": ["plan", "undo"],
                }
            ],
        )
        script = (tmp_path / "win-tidy" / "scripts" / "run.py").resolve()
        perm = persona_permission("claude", skills, persona_skills=["win-tidy"])
        assert f"Bash(python3 {script} plan:*)" in perm.allowed_tools
        assert f"Bash(python3 {script} undo:*)" in perm.allowed_tools

    @pytest.mark.parametrize("engine", ["cursor", "codex", "not-a-real-engine"])
    def test_unsupported_engines_raise(self, engine: str, tmp_path: Path) -> None:
        skills = _skill_with_commands(
            tmp_path,
            "alpha",
            [{"name": "alpha-cmd", "run": ["python3", "scripts/run.py"]}],
        )
        with pytest.raises(MltgntError) as exc_info:
            persona_permission(engine, skills, persona_skills=["alpha"])
        assert exc_info.value.code == "PERMISSION_ENGINE_UNSUPPORTED"

    def test_assembled_result_is_permission_instance(self, tmp_path: Path) -> None:
        skills = _skill_with_commands(tmp_path, "s", [{"name": "c", "run": ["true"]}])
        assert isinstance(persona_permission("claude", skills, ["s"]), Permission)
