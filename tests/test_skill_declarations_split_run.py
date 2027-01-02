"""Direct tests for skill declaration parsing, splitting, checking and running."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import mltgnt.config
from mltgnt.skill.declarations import (
    DeclarationError,
    DeclaredLine,
    check_declarations,
    parse_declaration_item,
    run_declaration,
    split_declarations,
)
from mltgnt.skill.models import Declaration, SkillMeta

TASK_UUID = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.delenv("REPO_ROOT", raising=False)


def _skill(tmp_path: Path, name: str, *decls: Declaration) -> SkillMeta:
    d = tmp_path / "skills" / name
    d.mkdir(parents=True, exist_ok=True)
    path = d / "SKILL.md"
    path.write_text(f"---\nname: {name}\n---\nbody\n", encoding="utf-8")
    return SkillMeta(
        name=name,
        description="d",
        argument_hint="",
        model=None,
        path=path,
        declarations=list(decls),
    )


def _skills(*metas: SkillMeta) -> dict[str, SkillMeta]:
    return {m.name: m for m in metas}


# 1. Frontmatter entries


def test_parse_valid_entry():
    d = parse_declaration_item(
        {
            "name": "DO_IT",
            "run": ["scripts/handler.py"],
            "payload": "json",
            "needs": ["a", "b"],
            "approval": True,
        }
    )
    assert d == Declaration(
        name="DO_IT",
        run=("scripts/handler.py",),
        payload="json",
        needs=("a", "b"),
        approval=True,
    )


def test_parse_defaults():
    d = parse_declaration_item({"name": "PING"})
    assert d.run == () and d.payload == "none" and d.needs == () and d.approval is False


@pytest.mark.parametrize(
    "item",
    [
        {"name": "lower"},
        {"name": "1ABC"},
        {"name": "A-B"},
        {},
        {"name": "X", "payload": "xml"},
        {"name": "X", "run": []},
        {"name": "X", "run": "scripts/h.py"},
        {"name": "X", "run": ["ok", 3]},
        {"name": "X", "run": ["ok", ""]},
        {"name": "X", "run": ["h"], "needs": "a"},
        {"name": "X", "run": ["h"], "needs": [1]},
        {"name": "X", "run": ["h"], "approval": "yes"},
        {"name": "X", "approval": True},
        {"name": "X", "needs": ["a"]},
        "not a mapping",
    ],
)
def test_parse_rejects_invalid(item):
    with pytest.raises(ValueError):
        parse_declaration_item(item)


def test_parse_memory_accepted():
    d = parse_declaration_item({"name": "NOTE", "payload": "text", "memory": True})
    assert d.memory is True
    assert parse_declaration_item({"name": "NOTE"}).memory is False


@pytest.mark.parametrize(
    "item",
    [
        {"name": "X", "payload": "text", "memory": "yes"},
        {"name": "X", "payload": "json", "memory": True},
        {"name": "X", "payload": "none", "memory": True},
        {"name": "X", "memory": True},
        {"name": "X", "payload": "text", "memory": True, "run": ["h"]},
    ],
)
def test_parse_memory_invalid(item):
    with pytest.raises(DeclarationError) as ei:
        parse_declaration_item(item)
    assert ei.value.code == "SKILL_DECLARATION_INVALID"
    assert ei.value.hint
    assert isinstance(ei.value, ValueError)


def test_parse_two_memory_entries_rejected():
    from mltgnt.skill.declarations import parse_declarations_frontmatter

    raw = [
        {"name": "A_NOTE", "payload": "text", "memory": True},
        {"name": "B_NOTE", "payload": "text", "memory": True},
    ]
    with pytest.raises(DeclarationError) as ei:
        parse_declarations_frontmatter(raw)
    assert ei.value.code == "SKILL_DECLARATION_INVALID"
    assert ei.value.hint and isinstance(ei.value, ValueError)
    assert "A_NOTE" in str(ei.value) and "B_NOTE" in str(ei.value)


def test_discover_logs_declaration_hint(tmp_path, caplog):
    from mltgnt.skill import discover

    d = tmp_path / "skills" / "bad"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        "---\nname: bad\ndescription: d\ndeclarations:\n"
        "  - name: NOTE\n    memory: true\n---\nbody\n",
        encoding="utf-8",
    )
    with caplog.at_level("ERROR"):
        metas = discover([tmp_path / "skills"])
    assert "bad" not in metas
    assert "(hint: set `payload: text`" in caplog.text


# 2. Line splitting


def _text_skills(tmp_path, name="demo", decl_name="NOTE", payload="text"):
    return _skills(
        _skill(tmp_path, name, Declaration(name=decl_name, run=("h.py",), payload=payload))
    )


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_split_keeps_line_endings(tmp_path, eol):
    skills = _text_skills(tmp_path)
    text = f"first{eol}NOTE: hi{eol}last{eol}"
    body, lines = split_declarations(text, skills)
    assert body == f"first{eol}last{eol}"
    assert [l.payload for l in lines] == ["hi"]


def test_split_no_trailing_newline(tmp_path):
    skills = _text_skills(tmp_path)
    body, lines = split_declarations("first\nNOTE: hi", skills)
    assert body == "first\n"
    assert len(lines) == 1


def test_split_text_without_declarations_unchanged(tmp_path):
    skills = _text_skills(tmp_path)
    text = "just\r\nsome text\nNOTE is not here"
    body, lines = split_declarations(text, skills)
    assert body == text and lines == []


def test_split_order_and_skill_info(tmp_path):
    a = _skill(tmp_path, "a", Declaration(name="ALPHA", run=("h.py",), payload="text"))
    b = _skill(tmp_path, "b", Declaration(name="BETA", run=("h.py",), payload="text"))
    body, lines = split_declarations("BETA: 1\nkeep\nALPHA: 2\n", _skills(a, b))
    assert body == "keep\n"
    assert [(l.skill, l.declaration.name, l.payload) for l in lines] == [
        ("b", "BETA", "1"),
        ("a", "ALPHA", "2"),
    ]
    assert lines[0].skill_dir == b.path.parent
    assert lines[0].raw == "BETA: 1"
    assert lines[0].mark == "ok"


@pytest.mark.parametrize(
    "line",
    [
        "- NOTE: hi",
        "* NOTE: hi",
        "1. NOTE: hi",
        "**NOTE**: hi",
        "`NOTE: hi`",
        "NOTE\N{FULLWIDTH COLON} hi",
        "note: hi",
        "NoTe:    hi   ",
    ],
)
def test_split_accepts_tolerant_forms(tmp_path, line):
    skills = _text_skills(tmp_path)
    body, lines = split_declarations(f"before\n{line}\nafter\n", skills)
    assert body == "before\nafter\n"
    assert len(lines) == 1
    assert lines[0].payload == "hi"


# 3. Allowed skills and missing colon


def test_split_not_allowed_removed_and_marked(tmp_path):
    a = _skill(tmp_path, "a", Declaration(name="ALPHA", run=("h.py",), payload="text"))
    b = _skill(tmp_path, "b", Declaration(name="BETA", run=("h.py",), payload="text"))
    body, lines = split_declarations("ALPHA: 1\nBETA: 2\n", _skills(a, b), allowed=["a"])
    assert body == ""
    assert [(l.skill, l.mark) for l in lines] == [("a", "ok"), ("b", "not_allowed")]


def test_split_allowed_empty_marks_all(tmp_path):
    skills = _text_skills(tmp_path)
    _, lines = split_declarations("NOTE: x\n", skills, allowed=[])
    assert lines[0].mark == "not_allowed"


def test_split_missing_colon_stays_in_body(tmp_path):
    skills = _text_skills(tmp_path)
    body, lines = split_declarations("NOTE\nok\n", skills)
    assert body == "NOTE\nok\n" and lines == []


def test_split_payload_none_without_colon_is_declared(tmp_path):
    skills = _text_skills(tmp_path, decl_name="PING", payload="none")
    body, lines = split_declarations("PING\nok\n", skills)
    assert body == "ok\n"
    assert lines[0].payload is None and lines[0].mark == "ok"


# 4. Unreadable JSON


def test_split_json_unreadable(tmp_path):
    skills = _text_skills(tmp_path, decl_name="DATA", payload="json")
    body, lines = split_declarations("DATA: {not json\n", skills)
    assert body == ""
    assert lines[0].mark == "unreadable" and lines[0].payload is None


def test_split_json_valid(tmp_path):
    skills = _text_skills(tmp_path, decl_name="DATA", payload="json")
    _, lines = split_declarations('DATA: {"k": [1, 2]}\n', skills)
    assert lines[0].mark == "ok"
    assert lines[0].payload == {"k": [1, 2]}


# 5. Startup check


def test_check_valid_passes(tmp_path):
    meta = _skill(tmp_path, "a", Declaration(name="ALPHA", run=("scripts/handler.py",), needs=("k",)))
    (meta.path.parent / "scripts").mkdir()
    (meta.path.parent / "scripts" / "handler.py").write_text("", encoding="utf-8")
    check_declarations(_skills(meta), provided=["k"])


def test_check_collects_all_reasons(tmp_path):
    a = _skill(tmp_path, "a", Declaration(name="SAME", run=("scripts/handler.py",), needs=("nope",)))
    b = _skill(tmp_path, "b", Declaration(name="SAME", run=("h",)))
    with pytest.raises(DeclarationError) as ei:
        check_declarations(_skills(a, b), provided=["k"])
    reasons = ei.value.reasons
    assert any("duplicate declaration name 'SAME'" in r for r in reasons)
    assert any("unknown context key 'nope'" in r for r in reasons)
    assert any("missing file 'scripts/handler.py'" in r for r in reasons)
    assert len(reasons) == 3
    assert isinstance(ei.value, ValueError)


def test_check_absolute_run_not_checked(tmp_path):
    meta = _skill(tmp_path, "a", Declaration(name="ALPHA", run=("/nonexistent/h.py",)))
    check_declarations(_skills(meta), provided=[])


# 6. Running a handler


@pytest.fixture
def ghdag(monkeypatch):
    """Fake the two ghdag boundary calls; record enqueued shell commands."""
    state = SimpleNamespace(
        orders=[],
        outcome="success",
        body="{}",
    )
    line = json.dumps({"uuid": TASK_UUID, "engine": "shell"})

    def _enqueue(self, steps, *a, **k):
        state.orders.extend(s.template for s in steps)
        return [line]

    def _wait(*_a, **_k):
        return SimpleNamespace(
            outcome=state.outcome,
            final_body=state.body,
            reply=None,
            output_tail="tail",
            done="",
            stderr_path=None,
            resumed=False,
        )

    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", _enqueue)
    monkeypatch.setattr("ghdag.pipeline.wait_result", _wait)
    return state


def _line(tmp_path, *, approval=False, mark="ok", payload="p") -> DeclaredLine:
    meta = _skill(
        tmp_path,
        "demo",
        Declaration(
            name="DO_IT", run=("scripts/handler.py",), payload="text", approval=approval
        ),
    )
    return DeclaredLine(
        skill="demo",
        skill_dir=meta.path.parent,
        declaration=meta.declarations[0],
        payload=payload,
        raw="DO_IT: p",
        mark=mark,
    )


def _run(tmp_path, line, **kw):
    return run_declaration(
        line,
        context={"k": "v"},
        jobs_dir=tmp_path / "jobs",
        exec_done_dir=tmp_path / "done",
        timeout=5,
        idempotency_key="key-1",
        **kw,
    )


def test_run_success(tmp_path, ghdag):
    ghdag.body = json.dumps({"text": "hello", "artifacts": ["a.txt", "b.txt"]})
    line = _line(tmp_path)
    res = _run(tmp_path, line)
    assert res.status == "done"
    assert res.text == "hello"
    assert res.artifacts == ("a.txt", "b.txt")

    files = list((tmp_path / "jobs" / "declarations").glob("*.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text(encoding="utf-8"))
    assert data == {"name": "DO_IT", "payload": "p", "context": {"k": "v"}}

    assert len(ghdag.orders) == 1
    order = ghdag.orders[0]
    handler = str((line.skill_dir / "scripts/handler.py").resolve())
    assert handler in order
    assert order.endswith(str(files[0]))


def test_run_success_defaults(tmp_path, ghdag):
    ghdag.body = "{}"
    res = _run(tmp_path, _line(tmp_path))
    assert (res.status, res.text, res.artifacts) == ("done", "", ())


def test_run_job_failure(tmp_path, ghdag):
    ghdag.outcome = "failed_exit"
    res = _run(tmp_path, _line(tmp_path))
    assert res.status == "failed" and res.detail


@pytest.mark.parametrize(
    "body",
    [
        "",
        "   \n",
        "not json",
        "[1, 2]",
        '"str"',
        '{"text": 5}',
        '{"artifacts": "a"}',
        '{"artifacts": [1]}',
    ],
)
def test_run_bad_stdout_fails(tmp_path, ghdag, body):
    ghdag.body = body
    res = _run(tmp_path, _line(tmp_path))
    assert res.status == "failed"
    assert res.detail


def test_run_without_run_fails(tmp_path, ghdag):
    line = _line(tmp_path)
    line = DeclaredLine(
        skill=line.skill,
        skill_dir=line.skill_dir,
        declaration=Declaration(name="PING", run=()),
        payload=None,
        raw="PING",
    )
    res = _run(tmp_path, line)
    assert res.status == "failed" and res.detail
    assert ghdag.orders == []


# 7. Lines that are not run


def test_run_needs_approval_not_enqueued(tmp_path, ghdag):
    res = _run(tmp_path, _line(tmp_path, approval=True))
    assert res.status == "needs_approval"
    assert ghdag.orders == []


def test_run_approved_runs(tmp_path, ghdag):
    ghdag.body = '{"text": "ok"}'
    res = _run(tmp_path, _line(tmp_path, approval=True), approved=True)
    assert res.status == "done" and res.text == "ok"
    assert len(ghdag.orders) == 1


@pytest.mark.parametrize("mark", ["not_allowed", "unreadable"])
def test_run_marked_lines_not_enqueued(tmp_path, ghdag, mark):
    res = _run(tmp_path, _line(tmp_path, mark=mark))
    assert res.status == mark
    assert ghdag.orders == []
    assert not (tmp_path / "jobs" / "declarations").exists()


def test_parse_continue_turn_accepted():
    d = parse_declaration_item({"name": "X", "run": ["h"], "approval": True, "continue_turn": True})
    assert d.continue_turn is True
    assert parse_declaration_item({"name": "X"}).continue_turn is False


@pytest.mark.parametrize(
    "item",
    [
        {"name": "X", "run": ["h"], "approval": True, "continue_turn": "yes"},
        {"name": "X", "run": ["h"], "continue_turn": True},
        {"name": "X", "run": ["h"], "approval": False, "continue_turn": True},
    ],
)
def test_parse_continue_turn_invalid(item):
    with pytest.raises(DeclarationError) as ei:
        parse_declaration_item(item)
    assert ei.value.code == "SKILL_DECLARATION_INVALID"
    assert ei.value.hint


# Fenced code blocks


def _note_skill(tmp_path: Path) -> dict[str, SkillMeta]:
    return _skills(_skill(tmp_path, "s", Declaration(name="NOTE", run=(), payload="text")))


def test_fence_keeps_declaration_in_body(tmp_path):
    text = "a\n```\nNOTE: quoted\n```\nNOTE: real\n"
    body, found = split_declarations(text, _note_skill(tmp_path))
    assert body == "a\n```\nNOTE: quoted\n```\n"
    assert [f.payload for f in found] == ["real"]


def test_tilde_fence_with_info_string(tmp_path):
    text = "~~~text\nNOTE: quoted\n~~~\n"
    body, found = split_declarations(text, _note_skill(tmp_path))
    assert body == text
    assert found == []


def test_longer_fence_not_closed_by_shorter(tmp_path):
    text = "````\n```\nNOTE: quoted\n```\n````\nNOTE: real\n"
    body, found = split_declarations(text, _note_skill(tmp_path))
    assert body == "````\n```\nNOTE: quoted\n```\n````\n"
    assert [f.payload for f in found] == ["real"]


def test_unclosed_fence_runs_to_end(tmp_path):
    text = "```\nNOTE: one\nNOTE: two\n"
    body, found = split_declarations(text, _note_skill(tmp_path))
    assert body == text
    assert found == []


def test_inline_backticks_outside_fence_still_match_and_crlf_kept(tmp_path):
    text = "a\r\n`NOTE: hi`\r\nb\r\n"
    body, found = split_declarations(text, _note_skill(tmp_path))
    assert body == "a\r\nb\r\n"
    assert [f.payload for f in found] == ["hi"]
