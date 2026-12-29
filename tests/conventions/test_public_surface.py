"""Public-surface conventions: ghdag imports, ``__all__`` names, CLI subcommands."""
import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "mltgnt"
OWN_PACKAGES = {"mltgnt", "ghdag"}


def _py_files():
    return sorted(SRC.rglob("*.py"))


def _is_ghdag(name: str) -> bool:
    return name == "ghdag" or name.startswith("ghdag.")


def _ghdag_import_hits(path: Path) -> list[str]:
    hits: list[str] = []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0 or not _is_ghdag(mod):
                continue
            if len(mod.split(".")) > 2:
                hits.append(f"{path}:{node.lineno} {mod}")
                continue
            module = importlib.import_module(mod)
            exported = getattr(module, "__all__", None)
            for alias in node.names:
                if exported is None or alias.name == "*" or alias.name not in exported:
                    hits.append(f"{path}:{node.lineno} {mod}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_ghdag(alias.name):
                    continue
                parts = alias.name.split(".")
                if len(parts) > 2:
                    hits.append(f"{path}:{node.lineno} {alias.name}")
                    continue
                try:
                    importlib.import_module(alias.name)
                except ImportError:
                    hits.append(f"{path}:{node.lineno} {alias.name}")
                    continue
                for i in range(1, len(parts)):
                    parent = importlib.import_module(".".join(parts[:i]))
                    last = parts[i]
                    if last not in getattr(parent, "__all__", ()) and last.startswith("_"):
                        hits.append(f"{path}:{node.lineno} {'.'.join(parts[:i])}.{last}")
    return hits


def test_ghdag_imports_are_public():
    hits: list[str] = []
    for path in _py_files():
        hits.extend(_ghdag_import_hits(path))
    assert not hits, "\n".join(hits)


def test_ghdag_import_hits_detects_deep_module(tmp_path):
    deep = tmp_path / "deep.py"
    deep.write_text("from ghdag.io.exec_jsonl import extract_uuid\n", encoding="utf-8")
    hits = _ghdag_import_hits(deep)
    assert len(hits) == 1
    assert "ghdag.io.exec_jsonl" in hits[0]

    ok = tmp_path / "ok.py"
    ok.write_text("from ghdag.io import extract_uuid\n", encoding="utf-8")
    assert _ghdag_import_hits(ok) == []


def _module_name(path: Path) -> str:
    rel = path.relative_to(SRC.parent).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _defines_all(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                return True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "__all__":
                return True
    return False


def _modules_with_all():
    names = []
    for path in _py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if _defines_all(tree):
            names.append(_module_name(path))
    return names


def _is_foreign_import_error(exc: ImportError) -> bool:
    name = getattr(exc, "name", None)
    return bool(name) and name.split(".")[0] not in OWN_PACKAGES


@pytest.mark.parametrize("module_name", _modules_with_all(), ids=lambda n: n)
def test_all_names_exist(module_name):
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        if _is_foreign_import_error(exc):
            pytest.skip(f"optional dependency missing: {exc.name}")
        raise
    missing = [f"{module_name}.{n}" for n in module.__all__ if not hasattr(module, n)]
    assert not missing, "\n".join(missing)


def _all_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                if isinstance(node.value, (ast.List, ast.Tuple)):
                    names |= {
                        e.value
                        for e in node.value.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, str)
                    }
    return names


def _unexported_imports(tree: ast.Module) -> list[str]:
    bound: set[str] = set()
    exported = _all_names(tree)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            for alias in node.names:
                bound.add(alias.asname or alias.name)
    return sorted(bound - exported)


def test_media_init_imports_are_exported():
    path = SRC / "media" / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = _unexported_imports(tree)
    assert not missing, f"imported but not in __all__: {missing}"


def test_unexported_imports_helper_detects_extra_import():
    src = "from a import X, Y\n__all__ = ['X']\n"
    assert _unexported_imports(ast.parse(src)) == ["Y"]


def test_media_import_does_not_load_adapters():
    code = (
        "import mltgnt.media, sys; "
        "bad = [m for m in ('mltgnt.media.slack', 'mltgnt.media.webchat') if m in sys.modules]; "
        "print(','.join(bad)); sys.exit(1 if bad else 0)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _cli_modules():
    return sorted(
        p.stem for p in (SRC / "cli").glob("*.py") if p.stem not in {"main", "__init__"}
    )


@pytest.mark.parametrize("command", _cli_modules())
def test_cli_module_has_subcommand_with_working_help(command, capsys):
    try:
        cli_main = importlib.import_module("mltgnt.cli.main")
    except ImportError as exc:
        if _is_foreign_import_error(exc):
            pytest.skip(f"optional dependency missing: {exc.name}")
        raise
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main([command, "--help"])
    capsys.readouterr()
    assert excinfo.value.code == 0


ASK_NAMES = [
    "Ask",
    "AskOption",
    "AskStatus",
    "AskStore",
    "AskStoreError",
    "AskInputError",
    "AskReceiver",
    "post_ask",
    "answer_from_reaction",
    "expire_asks",
]

CHAT_APPROVAL_NAMES = [
    "CHAT_APPROVAL_LIFETIME",
    "ChatApprovalPost",
    "chat_approval_store",
    "post_approval_ask",
    "chat_approval_reaction_hook",
    "resume_approved_asks",
]

SINGLE_OWNER_NAMES: dict[str, str] = {
    "Outcome": "mltgnt.skill.outcome",
    **{name: "mltgnt.ask" for name in ASK_NAMES},
    **{name: "mltgnt.skill.chat_approval" for name in CHAT_APPROVAL_NAMES},
}


def _foreign_owners(exports: dict[str, set[str]], owners: dict[str, str]) -> list[str]:
    hits = []
    for module, names in exports.items():
        for name in names:
            if name in owners and owners[name] != module:
                hits.append(f"{module}.{name}")
    return sorted(hits)


def test_single_owner_names_have_one_entrance():
    exports = {
        _module_name(path): _all_names(ast.parse(path.read_text(encoding="utf-8")))
        for path in _py_files()
    }
    assert _foreign_owners(exports, SINGLE_OWNER_NAMES) == []


def test_foreign_owners_helper_detects_second_entrance():
    exports = {
        "mltgnt.ask": {"AskStore"},
        "mltgnt.ask.store": {"AskStore"},
        "mltgnt.scheduler": {"Outcome"},
    }
    assert _foreign_owners(exports, SINGLE_OWNER_NAMES) == [
        "mltgnt.ask.store.AskStore",
        "mltgnt.scheduler.Outcome",
    ]


def test_ask_names_importable_from_package():
    import mltgnt.ask

    assert sorted(mltgnt.ask.__all__) == sorted(ASK_NAMES)
    for name in ASK_NAMES:
        assert hasattr(mltgnt.ask, name)


def test_chat_approval_names_importable():
    import mltgnt.skill.chat_approval as mod

    assert sorted(mod.__all__) == sorted(CHAT_APPROVAL_NAMES)
    for name in CHAT_APPROVAL_NAMES:
        assert hasattr(mod, name)
