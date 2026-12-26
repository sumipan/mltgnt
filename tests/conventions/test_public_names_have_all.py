"""Every ``from X import name`` inside mltgnt must name something in ``X.__all__``."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _module_name(src_root: Path, path: Path) -> str:
    parts = list(path.relative_to(src_root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _read_all(tree: ast.Module) -> set[str] | None:
    for node in tree.body:
        value = None
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            value = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
        ):
            value = node.value
        if isinstance(value, (ast.List, ast.Tuple)) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in value.elts
        ):
            return {e.value for e in value.elts}  # type: ignore[attr-defined]
    return None


def missing_all_names(src_root: Path) -> list[str]:
    pkg_root = src_root / "mltgnt"
    files = sorted(pkg_root.rglob("*.py"))
    trees: dict[str, ast.Module] = {}
    names: dict[Path, str] = {}
    for f in files:
        name = _module_name(src_root, f)
        names[f] = name
        trees[name] = ast.parse(f.read_text(encoding="utf-8"))
    exports = {name: _read_all(tree) for name, tree in trees.items()}

    hits: list[str] = []
    for f in files:
        mod = names[f]
        is_pkg = f.name == "__init__.py"
        for node in ast.walk(trees[mod]):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level == 0:
                target = node.module or ""
            else:
                base = mod.split(".")
                if not is_pkg:
                    base = base[:-1]
                if node.level - 1:
                    base = base[: -(node.level - 1)]
                target = ".".join(base + ([node.module] if node.module else []))
            if target not in trees:
                continue
            allowed = exports[target]
            if allowed is None:
                continue
            tdir = src_root.joinpath(*target.split("."))
            for alias in node.names:
                n = alias.name
                if n == "*" or (n.startswith("__") and n.endswith("__")):
                    continue
                if (tdir / f"{n}.py").exists() or (tdir / n / "__init__.py").exists():
                    continue
                if n not in allowed:
                    rel = f.relative_to(src_root).as_posix()
                    hits.append(f"{rel}:{node.lineno} imports {n} from {target}")
    return hits


def _pkg(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "mltgnt"
    root.mkdir()
    (root / "__init__.py").write_text("__all__ = []\n")
    for name, body in files.items():
        (root / name).write_text(body)
    return tmp_path


A = '__all__ = ["X"]\nX = 1\nY = 2\n'


def test_src_has_no_missing_all_names() -> None:
    assert missing_all_names(REPO / "src") == []


def test_reports_missing_name(tmp_path: Path) -> None:
    root = _pkg(tmp_path, {"a.py": A, "b.py": "def f():\n    from mltgnt.a import X, Y\n"})
    hits = missing_all_names(root)
    assert len(hits) == 1 and "imports Y from mltgnt.a" in hits[0]


def test_resolves_relative_import(tmp_path: Path) -> None:
    root = _pkg(tmp_path, {"a.py": A, "b.py": "from .a import Y\n"})
    hits = missing_all_names(root)
    assert len(hits) == 1 and "imports Y from mltgnt.a" in hits[0]


def test_empty_all_exports_nothing(tmp_path: Path) -> None:
    root = _pkg(tmp_path, {"a.py": "__all__: list[str] = []\nX = 1\n", "b.py": "from mltgnt.a import X\n"})
    assert len(missing_all_names(root)) == 1


def test_skips_submodules_and_dunders(tmp_path: Path) -> None:
    root = _pkg(tmp_path, {"b.py": "from mltgnt import sub, __version__\n"})
    (root / "mltgnt" / "sub.py").write_text("")
    assert missing_all_names(root) == []
