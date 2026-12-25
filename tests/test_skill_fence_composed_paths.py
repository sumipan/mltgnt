"""CLI tests for ``mltgnt skill fence``: composed skill paths/names and scopes."""

from __future__ import annotations

from pathlib import Path

import pytest

from mltgnt.cli.main import main


def _findings(tmp_path: Path, capsys, source: str) -> list[str]:
    skills = tmp_path / "skills"
    for name in ("alpha", "beta"):
        (skills / name).mkdir(parents=True, exist_ok=True)
        (skills / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n---\n", encoding="utf-8"
        )
    ledger = tmp_path / "ledger.txt"
    ledger.write_text("", encoding="utf-8")
    code = tmp_path / "mod.py"
    code.write_text(source, encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(["skill", "fence", str(skills), "--ledger", str(ledger), "--code", str(code)])
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if "V29" in ln]
    assert exc.value.code == (1 if out else 0)
    return lines


# --- behavior 3: skill path (form A) -------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        'def f(name):\n    return "skills/" + name + "/SKILL.md"\n',
        'def f(name):\n    return f"skills/{name}/run.py"\n',
        'def f(root, name):\n    return root / "skills" / name / "SKILL.md"\n',
        'import os\n\n\ndef f(name):\n    return os.path.join("skills", name, "x")\n',
        'from pathlib import Path\n\n\ndef f(name):\n    return Path("skills", name, "x")\n',
    ],
    ids=["concat", "fstring", "div-chain", "os-join", "path-ctor"],
)
def test_composed_skill_path_reported(tmp_path, capsys, source):
    lines = _findings(tmp_path, capsys, source)
    assert len(lines) == 1
    assert "V29" in lines[0] and "composed: skill path" in lines[0]
    assert str(tmp_path / "mod.py") + ":" in lines[0]


@pytest.mark.parametrize(
    "source",
    [
        'def f(root):\n    return root / "skills" / "gamma" / "SKILL.md"\n',
        'def f(name):\n    return root / "skills" / name\n',
        'from pathlib import Path\n\n\ndef f(name):\n    return Path("skills", name)\n',
        'def f(name):\n    return "skills/" + name\n',
        'def f(name):\n    return f"data/{name}/x"\n',
        'import os\n\n\ndef f(name):\n    return os.path.join("skills", "gamma", "x")\n',
    ],
    ids=["const-name", "too-short-div", "too-short-call", "no-tail", "no-skills", "const-join"],
)
def test_non_composed_path_not_reported(tmp_path, capsys, source):
    assert _findings(tmp_path, capsys, source) == []


def test_composed_path_in_module_class_and_nested_scopes(tmp_path, capsys):
    source = (
        'A = f"skills/{x}/a"\n'
        "class C:\n"
        '    B = f"skills/{x}/b"\n'
        "    def m(self, n):\n"
        '        return f"skills/{n}/c"\n'
        "def outer():\n"
        "    def inner(n):\n"
        '        return f"skills/{n}/d"\n'
        "    return inner\n"
    )
    lines = _findings(tmp_path, capsys, source)
    assert [ln.split(":")[1] for ln in lines] == ["1", "3", "5", "8"]


def test_composed_path_in_statement_forms(tmp_path, capsys):
    source = (
        "def f(n, items):\n"
        "    if n:\n"
        '        print(f"skills/{n}/a")\n'
        "    for i in items:\n"
        '        print(f"skills/{i}/b")\n'
        "    with open(n) as h:\n"
        '        print(f"skills/{n}/c")\n'
        "    try:\n"
        "        pass\n"
        "    except ValueError:\n"
        '        print(f"skills/{n}/d")\n'
        "    while n:\n"
        '        assert n, f"skills/{n}/e"\n'
        '        raise RuntimeError(f"skills/{n}/f")\n'
    )
    lines = _findings(tmp_path, capsys, source)
    assert [ln.split(":")[1] for ln in lines] == ["3", "5", "7", "11", "13", "14"]


def test_composed_path_in_decorator_default_and_comprehension(tmp_path, capsys):
    source = (
        "def deco(x):\n"
        "    return lambda f: f\n\n"
        '@deco(f"skills/{n}/a")\n'
        "def f(\n"
        '    a=f"skills/{n}/b",\n'
        "    *,\n"
        '    k=f"skills/{n}/c",\n'
        "):\n"
        '    return [x for x in f"skills/{a}/d" if x]\n'
    )
    lines = _findings(tmp_path, capsys, source)
    assert [ln.split(":")[1] for ln in lines] == ["4", "6", "8", "10"]


def test_composed_path_in_match_statement(tmp_path, capsys):
    source = (
        "def f(n):\n"
        "    match n:\n"
        "        case 1:\n"
        '            return f"skills/{n}/a"\n'
    )
    lines = _findings(tmp_path, capsys, source)
    assert [ln.split(":")[1] for ln in lines] == ["4"]


def test_composed_path_docstring_not_reported(tmp_path, capsys):
    source = 'def f(n):\n    """f"skills/{n}/x" is documented"""\n    return 1\n'
    assert _findings(tmp_path, capsys, source) == []


# --- behavior 3: skill name (form B) -------------------------------------------


@pytest.mark.parametrize(
    "source, skill",
    [
        ('def f():\n    a = "al"\n    return a + "pha"\n', "alpha"),
        ('def f():\n    a = "be"\n    return f"{a}ta"\n', "beta"),
        ('def f():\n    a = "al"\n    b = "pha"\n    return "".join([a, b])\n', "alpha"),
        ('def f():\n    a = "al"\n    return "".join((a, "pha"))\n', "alpha"),
        ('def f():\n    a = "skills/"\n    return a + "beta" + "/x"\n', "beta"),
        ('def f():\n    a = "al"\n    b = a + "p"\n    return b + "ha"\n', "alpha"),
        ('A = "al"\nB = A + "pha"\n', "alpha"),
        ('class C:\n    a = "al"\n    b = a + "pha"\n', "alpha"),
    ],
    ids=["add", "fstring", "join-list", "join-tuple", "path-prefix", "chain", "module", "class"],
)
def test_composed_skill_name_reported(tmp_path, capsys, source, skill):
    lines = _findings(tmp_path, capsys, source)
    assert lines, "expected a V29 finding"
    assert all(f"composed: skill name {skill}" in ln for ln in lines)


def test_plain_constant_skill_name_not_composed(tmp_path, capsys):
    assert _findings(tmp_path, capsys, 'def f():\n    return "alpha"\n') == []


def test_unfoldable_expressions_not_reported(tmp_path, capsys):
    source = (
        "import os\n\n\n"
        "def f():\n"
        '    a = os.environ["X"]\n'
        '    b = "al" + a\n'
        '    c = "".join([a, "pha"])\n'
        '    d = "".join(["al", 1])\n'
        '    e = "-".join(["al", "pha"])\n'
        "    return b, c, d, e\n"
    )
    assert _findings(tmp_path, capsys, source) == []


def test_fold_length_limit(tmp_path, capsys):
    source = (
        "def f():\n"
        '    a = "x" * 3\n'
        f'    b = "{"x" * 4000}"\n'
        '    return b + b + "alpha"\n'
    )
    assert _findings(tmp_path, capsys, source) == []


# --- behavior 4: scope tracking ------------------------------------------------


def test_assignment_in_other_function_is_not_folded(tmp_path, capsys):
    source = (
        "def one():\n"
        '    a = "al"\n'
        "    return a\n\n\n"
        "def two():\n"
        '    return a + "pha"\n'
    )
    assert _findings(tmp_path, capsys, source) == []


def test_module_assignment_not_visible_in_function(tmp_path, capsys):
    source = 'A = "al"\n\n\ndef f():\n    return A + "pha"\n'
    assert _findings(tmp_path, capsys, source) == []


def test_name_assigned_twice_is_not_folded(tmp_path, capsys):
    source = 'def f():\n    a = "al"\n    a = "xx"\n    return a + "pha"\n'
    assert _findings(tmp_path, capsys, source) == []


def test_augmented_assignment_counts_as_second_assignment(tmp_path, capsys):
    source = 'def f():\n    a = "al"\n    a += "pha"\n    return a\n'
    assert _findings(tmp_path, capsys, source) == []


def test_function_parameter_is_not_folded(tmp_path, capsys):
    source = 'def f(a):\n    a = "al"\n    return a + "pha"\n'
    assert _findings(tmp_path, capsys, source) == []


def test_loop_target_is_not_a_constant_assignment(tmp_path, capsys):
    source = (
        "def f(xs):\n"
        '    for a in ["al"]:\n'
        '        pass\n'
        '    return a + "pha"\n'
    )
    assert _findings(tmp_path, capsys, source) == []


def test_same_name_in_two_functions_folds_independently(tmp_path, capsys):
    source = (
        "def one():\n"
        '    a = "al"\n'
        '    return a + "pha"\n\n\n'
        "def two():\n"
        '    a = "zz"\n'
        '    return a + "pha"\n'
    )
    lines = _findings(tmp_path, capsys, source)
    assert len(lines) == 1 and ":3:" in lines[0]


def test_nested_function_has_its_own_scope(tmp_path, capsys):
    source = (
        "def outer():\n"
        '    a = "al"\n'
        "    def inner():\n"
        '        return a + "pha"\n'
        "    return inner\n"
    )
    assert _findings(tmp_path, capsys, source) == []


def test_async_function_scope(tmp_path, capsys):
    source = 'async def f():\n    a = "al"\n    return a + "pha"\n'
    lines = _findings(tmp_path, capsys, source)
    assert len(lines) == 1 and "skill name alpha" in lines[0]


def test_findings_deduplicated_per_line_and_description(tmp_path, capsys):
    source = 'def f(n):\n    return f"skills/{n}/a", f"skills/{n}/b"\n'
    lines = _findings(tmp_path, capsys, source)
    assert len(lines) == 1
