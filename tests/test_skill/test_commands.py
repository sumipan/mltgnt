"""tests/test_skill/test_commands.py — command_argvs resolution (Issue #10103)."""
from __future__ import annotations

from pathlib import Path

from mltgnt.skill.commands import command_argvs
from mltgnt.skill.loader import build_meta
from mltgnt.skill.models import SkillMeta


def _skill_with_commands(
    tmp_path: Path,
    name: str,
    commands: list[dict],
) -> SkillMeta:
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
    return build_meta(
        {"name": name, "description": "desc", "commands": commands},
        skill_md,
    )


class TestCommandArgvs:
    """Issue #10078 W4: resolved argv lists per persona (Issue #10103)."""

    def test_resolves_run_paths_and_expands_subcommands(self, tmp_path: Path) -> None:
        meta = _skill_with_commands(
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
        got = command_argvs({"win-tidy": meta})
        assert got == {
            "win-tidy": (
                ("python3", str(script), "plan"),
                ("python3", str(script), "undo"),
            )
        }

    def test_persona_skills_filters_which_commands_are_returned(
        self, tmp_path: Path
    ) -> None:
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
        skills = {"alpha": alpha, "beta": beta}
        alpha_script = (tmp_path / "alpha" / "scripts" / "run.py").resolve()

        assert command_argvs(skills, persona_skills=["alpha"]) == {
            "alpha-cmd": (("python3", str(alpha_script)),)
        }
        assert set(command_argvs(skills, persona_skills=None)) == {
            "alpha-cmd",
            "beta-cmd",
        }

    def test_skills_without_commands_are_omitted(self, tmp_path: Path) -> None:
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
        skills = {"plain": plain, "with-cmd": with_cmd}
        assert command_argvs(skills) == {
            "only": (
                (
                    "python3",
                    str((tmp_path / "with-cmd" / "scripts" / "run.py").resolve()),
                ),
            )
        }
