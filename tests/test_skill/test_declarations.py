"""Tests for mltgnt.skill.declarations (Issue #8367)."""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.skill.declarations import (
    DeclarationError,
    DeclaredLine,
    check_declarations,
    parse_declaration_item,
    run_declaration,
    split_declarations,
)
from mltgnt.skill.models import Declaration, SkillMeta
from mltgnt.skill.outcome import Outcome


def _meta(
    name: str,
    path: Path,
    *,
    declarations: list[Declaration] | None = None,
) -> SkillMeta:
    return SkillMeta(
        name=name,
        description="desc",
        argument_hint="",
        model=None,
        path=path,
        declarations=declarations or [],
    )


class TestSplitDeclarations:
    @pytest.fixture
    def store_skill(self, tmp_path: Path) -> dict[str, SkillMeta]:
        skill_dir = tmp_path / "store"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("---\nname: store\ndescription: d\n---\n", encoding="utf-8")
        decl = Declaration(
            name="STORE_ADD",
            run=("python3", "scripts/add.py"),
            payload="json",
        )
        return {"store": _meta("store", skill_md, declarations=[decl])}

    @pytest.mark.parametrize(
        "line",
        [
            'STORE_ADD: {"name": "x"}',
            '- STORE_ADD: {"name": "x"}',
            '* STORE_ADD: {"name": "x"}',
            f'{chr(0x30fb)} STORE_ADD: {{"name": "x"}}',
            '1. STORE_ADD: {"name": "x"}',
            f'{chr(0x2022)} STORE_ADD: {{"name": "x"}}',
            '__STORE_ADD__: {"name": "x"}',
            '`STORE_ADD: {"name": "x"}`',
            '`STORE_ADD:` {"name": "x"}',
            "**STORE_ADD**: {\"name\": \"x\"}",
            f'store_add{chr(0xff1a)} {{"name": "x"}}',
        ],
    )
    def test_split_tolerant_forms(
        self, store_skill: dict[str, SkillMeta], line: str
    ) -> None:
        body = f"hello\n{line}\nworld"
        cleaned, lines = split_declarations(body, store_skill)
        assert "STORE_ADD" not in cleaned and "store_add" not in cleaned.lower()
        assert len(lines) == 1
        assert lines[0].declaration.name == "STORE_ADD"
        assert lines[0].payload == {"name": "x"}

    def test_split_keeps_undeclared_names(self, store_skill: dict[str, SkillMeta]) -> None:
        body = "OTHER_THING: x\nSTORE_ADD: {\"n\": 1}\n"
        cleaned, lines = split_declarations(body, store_skill)
        assert "OTHER_THING: x" in cleaned
        assert len(lines) == 1

    def test_not_allowed_is_removed_and_not_enqueued(
        self, store_skill: dict[str, SkillMeta], tmp_path: Path
    ) -> None:
        body = "STORE_ADD: {}\n"
        cleaned, lines = split_declarations(body, store_skill, allowed=set())
        assert "STORE_ADD" not in cleaned
        assert lines[0].mark == "not_allowed"

        with patch("mltgnt.bridges.ghdag_bridge.run_job") as mock_eq:
            result = run_declaration(
                lines[0],
                context={},
                jobs_dir=tmp_path / "jobs",
                exec_done_dir=tmp_path / "done",
                timeout=1.0,
                idempotency_key="k1",
            )
            mock_eq.assert_not_called()
        assert result.status == "not_allowed"

    def test_unreadable_json_is_removed_and_not_enqueued(
        self, store_skill: dict[str, SkillMeta], tmp_path: Path
    ) -> None:
        body = "STORE_ADD: not-json\n"
        _, lines = split_declarations(body, store_skill)
        assert lines[0].mark == "unreadable"
        with patch("mltgnt.bridges.ghdag_bridge.run_job") as mock_eq:
            result = run_declaration(
                lines[0],
                context={},
                jobs_dir=tmp_path / "jobs",
                exec_done_dir=tmp_path / "done",
                timeout=1.0,
                idempotency_key="k2",
            )
            mock_eq.assert_not_called()
        assert result.status == "unreadable"


    def test_colon_optional_only_for_none_payload(self, tmp_path: Path) -> None:
        skill_md = tmp_path / "fin" / "SKILL.md"
        skill_md.parent.mkdir()
        skills = {
            "fin": _meta(
                "fin",
                skill_md,
                declarations=[
                    Declaration(name="FINANCE_BUILD", run=("true",)),
                    Declaration(name="SELF_QUOTE", run=("true",), payload="text"),
                ],
            )
        }
        cleaned, lines = split_declarations("a\n- FINANCE_BUILD\nSELF_QUOTE\nb", skills)
        assert cleaned == "a\nSELF_QUOTE\nb"
        assert [ln.declaration.name for ln in lines] == ["FINANCE_BUILD"]
        assert lines[0].payload is None

    def test_split_preserves_line_endings(self, store_skill: dict[str, SkillMeta]) -> None:
        cleaned, lines = split_declarations(
            'a\r\nSTORE_ADD: {"n": 1}\r\nb\n', store_skill
        )
        assert cleaned == "a\r\nb\n"
        assert lines[0].raw == 'STORE_ADD: {"n": 1}'


class TestCheckDeclarations:
    @staticmethod
    def _skill(tmp_path: Path, name: str, decls: list[Declaration]) -> SkillMeta:
        md = tmp_path / name / "SKILL.md"
        (md.parent / "scripts").mkdir(parents=True, exist_ok=True)
        (md.parent / "scripts" / "ok.py").write_text("x", encoding="utf-8")
        return _meta(name, md, declarations=decls)

    def test_check_declarations_ok(self, tmp_path: Path) -> None:
        skills = {
            "a": self._skill(
                tmp_path, "a", [Declaration(name="A", run=("python3", "scripts/ok.py"), needs=("poster",))]
            )
        }
        assert check_declarations(skills, provided={"poster"}) is None

    def test_check_declarations_duplicate_alone(self, tmp_path: Path) -> None:
        skills = {
            "a": self._skill(
                tmp_path,
                "a",
                [
                    Declaration(name="A", run=("python3", "scripts/ok.py")),
                    Declaration(name="A", run=("python3", "scripts/ok.py")),
                ],
            )
        }
        with pytest.raises(DeclarationError) as exc_info:
            check_declarations(skills, provided=())
        assert len(exc_info.value.reasons) == 1
        assert "duplicate" in exc_info.value.reasons[0]

    def test_check_declarations_missing_file_alone(self, tmp_path: Path) -> None:
        skills = {
            "a": self._skill(tmp_path, "a", [Declaration(name="A", run=("python3", "scripts/no.py"))])
        }
        with pytest.raises(DeclarationError) as exc_info:
            check_declarations(skills, provided=())
        assert len(exc_info.value.reasons) == 1
        assert "missing file" in exc_info.value.reasons[0]

    def test_check_declarations_unknown_need_alone(self, tmp_path: Path) -> None:
        skills = {
            "a": self._skill(
                tmp_path, "a", [Declaration(name="A", run=("python3", "scripts/ok.py"), needs=("x",))]
            )
        }
        with pytest.raises(DeclarationError) as exc_info:
            check_declarations(skills, provided={"poster"})
        assert len(exc_info.value.reasons) == 1
        assert "unknown context key" in exc_info.value.reasons[0]

    def test_check_declarations_collects_reasons(self, tmp_path: Path) -> None:
        d1 = tmp_path / "a" / "SKILL.md"
        d2 = tmp_path / "b" / "SKILL.md"
        d1.parent.mkdir(parents=True)
        d2.parent.mkdir(parents=True)
        script_a = d1.parent / "scripts" / "a.py"
        script_a.parent.mkdir(parents=True)
        script_a.write_text("x", encoding="utf-8")

        decl_a = Declaration(
            name="DUP",
            run=("python3", "scripts/a.py"),
            needs=("poster",),
        )
        decl_b = Declaration(
            name="DUP",
            run=("python3", "scripts/missing.py"),
            needs=("unknown_need",),
        )
        skills = {
            "a": _meta("a", d1, declarations=[decl_a]),
            "b": _meta("b", d2, declarations=[decl_b]),
        }
        with pytest.raises(DeclarationError) as exc_info:
            check_declarations(skills, provided=frozenset({"poster"}))
        reasons = exc_info.value.reasons
        assert len(reasons) == 3
        assert any("duplicate" in r for r in reasons)
        assert any("missing file" in r for r in reasons)
        assert any("unknown context key" in r for r in reasons)


class TestRunDeclaration:
    def test_run_declaration_enqueues_shell_job(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "skill"
        skill_dir.mkdir()
        script = skill_dir / "scripts" / "run.py"
        script.parent.mkdir()
        script.write_text("print(1)", encoding="utf-8")

        decl = Declaration(name="RUN_ME", run=("python3", "scripts/run.py"), payload="none")
        line = DeclaredLine(
            skill="skill",
            skill_dir=skill_dir,
            declaration=decl,
            payload=None,
            raw="RUN_ME",
        )
        jobs_dir = tmp_path / "jobs"
        captured: dict = {}

        def fake_enqueue(cmd, engine, model, timeout, idem, jd, ed):
            captured["cmd"] = cmd
            captured["engine"] = engine
            captured["model"] = model
            input_json = Path(shlex.split(cmd)[-1])
            assert input_json.is_file()
            assert input_json.parent == jobs_dir / "declarations"
            data = json.loads(input_json.read_text(encoding="utf-8"))
            assert data["name"] == "RUN_ME"
            assert data["context"] == {"poster": "U1"}
            return Outcome.ok('{"text": "ok"}')

        with patch(
            "mltgnt.bridges.ghdag_bridge.run_job",
            side_effect=fake_enqueue,
        ):
            run_declaration(
                line,
                context={"poster": "U1"},
                jobs_dir=jobs_dir,
                exec_done_dir=tmp_path / "done",
                timeout=30.0,
                idempotency_key="idem-1",
            )

        assert captured["engine"] == "shell"
        assert captured["model"] == "bash"
        argv = shlex.split(captured["cmd"])
        assert argv[0] == "python3"
        assert argv[1] == str(script.resolve())
        assert Path(argv[-1]).parent == jobs_dir / "declarations"

    def test_run_declaration_input_file_has_payload(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "skill"
        skill_dir.mkdir()
        decl = Declaration(name="ADD", run=("echo",), payload="json")
        line = DeclaredLine(
            skill="skill", skill_dir=skill_dir, declaration=decl,
            payload={"n": 1}, raw='ADD: {"n": 1}',
        )
        with patch(
            "mltgnt.bridges.ghdag_bridge.run_job",
            return_value=Outcome.ok("{}"),
        ) as mock_eq:
            result = run_declaration(
                line, context={"c": 2}, jobs_dir=tmp_path / "jobs",
                exec_done_dir=tmp_path / "done", timeout=1.0, idempotency_key="k",
            )
        assert result.status == "done"
        cmd = mock_eq.call_args.args[0]
        input_path = Path(shlex.split(cmd)[-1])
        data = json.loads(input_path.read_text(encoding="utf-8"))
        assert data == {"name": "ADD", "payload": {"n": 1}, "context": {"c": 2}}

    def test_run_declaration_rejects_dollar(self, tmp_path: Path) -> None:
        decl = Declaration(name="X", run=("echo", "$HOME"))
        line = DeclaredLine(
            skill="s", skill_dir=tmp_path, declaration=decl, payload=None, raw="X",
        )
        with patch("mltgnt.bridges.ghdag_bridge.run_job") as mock_eq:
            with pytest.raises(ValueError):
                run_declaration(
                    line, context={}, jobs_dir=tmp_path / "jobs",
                    exec_done_dir=tmp_path / "done", timeout=1.0, idempotency_key="k",
                )
            mock_eq.assert_not_called()
        assert not (tmp_path / "jobs" / "declarations").exists()

    def test_run_declaration_duplicate_key_is_failed_duplicate(
        self, tmp_path: Path
    ) -> None:
        """AC12: an already-submitted idempotency key is failed / DUPLICATE."""
        skill_dir = tmp_path / "s"
        skill_dir.mkdir()
        decl = Declaration(name="X", run=("echo", "hi"), payload="none")
        line = DeclaredLine(
            skill="s", skill_dir=skill_dir, declaration=decl, payload=None, raw="X",
        )
        with patch(
            "mltgnt.bridges.ghdag_bridge.run_job",
            return_value=Outcome.skipped("DUPLICATE"),
        ):
            result = run_declaration(
                line,
                context={},
                jobs_dir=tmp_path / "jobs",
                exec_done_dir=tmp_path / "done",
                timeout=1.0,
                idempotency_key="k",
            )
        assert result.status == "failed"
        assert result.detail == "DUPLICATE"

    @pytest.mark.parametrize(
        "enqueue_ret, expected_status, expected_text, expected_detail",
        [
            (Outcome.ok('{"text": "t", "artifacts": ["a"]}'), "done", "t", ""),
            (Outcome.failed("FAILED_EXIT", "1"), "failed", "", "FAILED_EXIT: 1"),
            (Outcome.ok("not json"), "failed", "", ""),
            (Outcome.ok('{"text": "t"}'), "done", "t", ""),
            (Outcome.ok(""), "failed", "", "empty stdout"),
            (Outcome.skipped("DUPLICATE"), "failed", "", "DUPLICATE"),
        ],
    )
    def test_run_declaration_result_status(
        self,
        tmp_path: Path,
        enqueue_ret: Outcome,
        expected_status: str,
        expected_text: str,
        expected_detail: str,
    ) -> None:
        skill_dir = tmp_path / "s"
        skill_dir.mkdir()
        decl = Declaration(name="X", run=("echo", "hi"), payload="none")
        line = DeclaredLine(
            skill="s",
            skill_dir=skill_dir,
            declaration=decl,
            payload=None,
            raw="X",
        )
        with patch(
            "mltgnt.bridges.ghdag_bridge.run_job",
            return_value=enqueue_ret,
        ):
            result = run_declaration(
                line,
                context={},
                jobs_dir=tmp_path / "jobs",
                exec_done_dir=tmp_path / "done",
                timeout=1.0,
                idempotency_key="k",
            )
        assert result.status == expected_status
        assert result.text == expected_text
        if expected_detail:
            assert result.detail == expected_detail
        elif expected_status == "failed" and enqueue_ret.outcome == "ok":
            assert result.detail
        if expected_status == "done":
            assert result.artifacts == (("a",) if "artifacts" in enqueue_ret.body else ())


def test_parse_declaration_item_reads_approval_true() -> None:
    """Issue #9312 AC-1."""
    decl = parse_declaration_item(
        {"name": "POST_OUT", "run": ["echo", "hi"], "approval": True}
    )
    assert decl.approval is True


def test_parse_declaration_item_approval_defaults_false() -> None:
    """Issue #9312 AC-2."""
    decl = parse_declaration_item({"name": "POST_OUT", "run": ["echo", "hi"]})
    assert decl.approval is False


@pytest.mark.parametrize("bad_approval", ["yes", 1, None])
def test_parse_declaration_item_rejects_non_bool_approval(bad_approval: object) -> None:
    """Issue #9312 AC-3."""
    with pytest.raises(ValueError, match="approval"):
        parse_declaration_item(
            {
                "name": "POST_OUT",
                "run": ["echo", "hi"],
                "approval": bad_approval,
            }
        )


def test_run_declaration_needs_approval_when_not_approved(tmp_path: Path) -> None:
    """Issue #9312 AC-4."""
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    decl = Declaration(
        name="POST_OUT",
        run=("echo", "hi"),
        approval=True,
    )
    line = DeclaredLine(
        skill="skill",
        skill_dir=skill_dir,
        declaration=decl,
        payload=None,
        raw="POST_OUT",
    )
    jobs_dir = tmp_path / "jobs"
    with patch("mltgnt.bridges.ghdag_bridge.run_job") as mock_eq:
        result = run_declaration(
            line,
            context={},
            jobs_dir=jobs_dir,
            exec_done_dir=tmp_path / "done",
            timeout=1.0,
            idempotency_key="k-approval",
            approved=False,
        )
        mock_eq.assert_not_called()
    assert result.status == "needs_approval"
    assert not (jobs_dir / "declarations").exists()


@pytest.mark.parametrize(
    "idempotency_key",
    [
        "patrol:j:approval:matrix.ops:$abc/def",
        "scheduler:j:2026-12-14T09:00:00+09:00:decl:0",
    ],
)
def test_run_declaration_accepts_any_key_characters(
    tmp_path: Path, idempotency_key: str
) -> None:
    """Issue #9948 AC1."""
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    script = skill_dir / "scripts" / "run.py"
    script.parent.mkdir()
    script.write_text("print(1)", encoding="utf-8")
    decl = Declaration(name="RUN_ME", run=("python3", "scripts/run.py"), payload="none")
    line = DeclaredLine(
        skill="skill",
        skill_dir=skill_dir,
        declaration=decl,
        payload=None,
        raw="RUN_ME",
    )
    jobs_dir = tmp_path / "jobs"
    captured_idem: list[str] = []

    def fake_run_job(cmd, engine, model, timeout, idem, jd, ed):
        captured_idem.append(idem)
        input_path = Path(shlex.split(cmd)[-1])
        assert input_path.parent == jobs_dir / "declarations"
        decl_files = list((jobs_dir / "declarations").iterdir())
        assert len(decl_files) == 1
        assert decl_files[0] == input_path
        return Outcome.ok('{"text": ""}')

    with patch(
        "mltgnt.bridges.ghdag_bridge.run_job",
        side_effect=fake_run_job,
    ):
        result = run_declaration(
            line,
            context={},
            jobs_dir=jobs_dir,
            exec_done_dir=tmp_path / "done",
            timeout=30.0,
            idempotency_key=idempotency_key,
        )
    assert result.status == "done"
    assert captured_idem == [idempotency_key]


def test_run_declaration_input_name_follows_key(tmp_path: Path) -> None:
    """Issue #9948 AC2."""
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    decl = Declaration(name="X", run=("echo", "hi"), payload="none")
    line = DeclaredLine(
        skill="s",
        skill_dir=skill_dir,
        declaration=decl,
        payload=None,
        raw="X",
    )
    paths: list[str] = []

    def fake_run_job(cmd, *_args, **_kwargs):
        paths.append(shlex.split(cmd)[-1])
        return Outcome.ok('{"text": ""}')

    with patch(
        "mltgnt.bridges.ghdag_bridge.run_job",
        side_effect=fake_run_job,
    ):
        jobs = dict(
            jobs_dir=tmp_path / "jobs",
            exec_done_dir=tmp_path / "done",
            timeout=1.0,
        )
        run_declaration(line, context={}, idempotency_key="k:$a", **jobs)
        run_declaration(line, context={}, idempotency_key="k:$a", **jobs)
        run_declaration(line, context={}, idempotency_key="k:$b", **jobs)
    assert paths[0] == paths[1]
    assert paths[2] != paths[0]


def test_run_declaration_enqueues_approval_declaration_when_approved(
    tmp_path: Path,
) -> None:
    """Issue #9312 AC-5."""
    skill_dir = tmp_path / "skill"
    skill_dir.mkdir()
    decl = Declaration(
        name="POST_OUT",
        run=("echo", "hi"),
        approval=True,
    )
    line = DeclaredLine(
        skill="skill",
        skill_dir=skill_dir,
        declaration=decl,
        payload=None,
        raw="POST_OUT",
    )
    with patch(
        "mltgnt.bridges.ghdag_bridge.run_job",
        return_value=Outcome.ok('{"text": ""}'),
    ) as mock_eq:
        result = run_declaration(
            line,
            context={},
            jobs_dir=tmp_path / "jobs",
            exec_done_dir=tmp_path / "done",
            timeout=1.0,
            idempotency_key="k-approved",
            approved=True,
        )
        mock_eq.assert_called_once()
    assert result.status == "done"


class TestBuildRunCommand:
    def test_build_run_command_resolves_paths_and_appends_suffix(
        self, tmp_path: Path
    ) -> None:
        """Issue #8626 AC-8: path resolution and suffix append."""
        import shlex

        from mltgnt.skill.declarations import build_run_command

        skill_dir = tmp_path / "skill"
        skill_dir.mkdir()
        script = skill_dir / "scripts" / "h.py"
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("# stub", encoding="utf-8")

        cmd = build_run_command(
            ("python3", "scripts/h.py", "--x"),
            skill_dir,
            ("/abs/in.json",),
        )
        expected = shlex.join(
            [
                "python3",
                str((skill_dir / "scripts/h.py").resolve()),
                "--x",
                "/abs/in.json",
            ]
        )
        assert cmd == expected


class TestImportOrder:
    def test_import_order(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src = str(repo_root / "src")
        for first, second in (
            ("mltgnt.skill.declarations", "mltgnt.bridges.ghdag_bridge"),
            ("mltgnt.bridges.ghdag_bridge", "mltgnt.skill.declarations"),
        ):
            code = f"import {first}; import {second}"
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=repo_root,
                env={**dict(**__import__("os").environ), "PYTHONPATH": src},
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, proc.stderr


def test_runless_declaration_parses_with_empty_run() -> None:
    """Issue #9705 AC3."""
    decl = parse_declaration_item({"name": "LATER", "payload": "text"})
    assert decl.run == ()


def test_runless_declaration_rejects_approval_without_run() -> None:
    """Issue #9705 AC3."""
    with pytest.raises(ValueError):
        parse_declaration_item(
            {"name": "LATER", "payload": "text", "approval": True}
        )
