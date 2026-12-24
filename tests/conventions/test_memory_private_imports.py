"""No module outside mltgnt.memory may import a private memory module."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "mltgnt"
PREFIX = "mltgnt.memory._"


def test_no_private_memory_imports_outside_memory():
    hits = []
    for path in sorted(SRC.rglob("*.py")):
        if (SRC / "memory") in path.parents:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 0 and mod.startswith(PREFIX):
                    hits.append(f"{path}:{node.lineno} {mod}")
                elif node.level == 0 and mod == "mltgnt.memory":
                    hits += [f"{path}:{node.lineno} {mod}.{a.name}" for a in node.names if a.name.startswith("_")]
            elif isinstance(node, ast.Import):
                hits += [f"{path}:{node.lineno} {a.name}" for a in node.names if a.name.startswith(PREFIX)]
    assert not hits, "\n".join(hits)
