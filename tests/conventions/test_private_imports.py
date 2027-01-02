"""No module may import a private module or name of another top-level package."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "mltgnt"

ALLOWED_MODULES = frozenset(
    {
        "mltgnt._atomic_write",
        "mltgnt._fence_common",
        "mltgnt._jsonl_lines",
        "mltgnt._punctuation",
        "mltgnt._source_markers",
        "mltgnt._turn_display",
    }
)
ALLOWED_NAMES: frozenset[tuple[str, str, str]] = frozenset()


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _module_parts(path: Path, root: Path) -> list[str]:
    rel = path.relative_to(root.parent)
    parts = list(rel.with_suffix("").parts)
    return parts


def _private_import_hits(path: Path, root: Path = SRC) -> list[str]:
    parts = _module_parts(path, root)  # e.g. ["mltgnt", "media", "hub", "server"]
    is_init = parts[-1] == "__init__"
    pkg_parts = parts[:-1] if is_init else parts[:-1]
    owner = ".".join(parts[:2]) if len(parts) > 1 else parts[0]
    rel_posix = "src/" + "/".join(parts) + ".py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    hits: list[str] = []

    def foreign(mod: str) -> bool:
        if not mod.startswith("mltgnt."):
            return False
        top = ".".join(mod.split(".")[:2])
        return top != owner

    def private_module(mod: str) -> bool:
        if mod in ALLOWED_MODULES or any(mod.startswith(m + ".") for m in ALLOWED_MODULES):
            return False
        return any(p.startswith("_") for p in mod.split(".")[1:])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if foreign(a.name) and private_module(a.name):
                    hits.append(f"{rel_posix}:{node.lineno} import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                mod = ".".join(base + ([mod] if mod else []))
            if not foreign(mod):
                continue
            if private_module(mod):
                hits.append(f"{rel_posix}:{node.lineno} from {mod}")
                continue
            for a in node.names:
                if (
                    a.name.startswith("_")
                    and not _is_dunder(a.name)
                    and (rel_posix, mod, a.name) not in ALLOWED_NAMES
                    and mod not in ALLOWED_MODULES
                ):
                    hits.append(f"{rel_posix}:{node.lineno} from {mod} import {a.name}")
    return hits


def test_no_cross_package_private_imports():
    hits: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        hits += _private_import_hits(path)
    assert not hits, "\n".join(hits)


def test_private_import_hits_detects_violation(tmp_path):
    root = tmp_path / "mltgnt"
    (root / "cli").mkdir(parents=True)
    bad = root / "cli" / "x.py"
    bad.write_text("from mltgnt.skill._fence import check_fence\n", encoding="utf-8")
    assert len(_private_import_hits(bad, root)) == 1


def test_private_import_hits_clean(tmp_path):
    root = tmp_path / "mltgnt"
    (root / "cli").mkdir(parents=True)
    ok = root / "cli" / "y.py"
    ok.write_text(
        "from mltgnt.skill import check_fence\n"
        "from mltgnt._fence_common import _helper\n"
        "from mltgnt import __version__\n"
        "from . import _own\n"
        "from mltgnt.cli._own import z\n",
        encoding="utf-8",
    )
    assert _private_import_hits(ok, root) == []
