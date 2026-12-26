"""README "Public API" and extension point tables name only public modules and ``__all__`` names."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
README = ROOT / "README.md"
CONVERSATION = "mltgnt.conversation"


def _section(text: str, heading: str) -> list[str]:
    lines = text.splitlines()
    out: list[str] = []
    inside = False
    for line in lines:
        if line.startswith("## "):
            if inside:
                break
            inside = line[3:].strip() == heading
            continue
        if inside:
            out.append(line)
    return out


def _cells(line: str) -> list[str]:
    body = line.strip()
    if not body.startswith("|"):
        return []
    parts = re.split(r"(?<!\\)\|", body)[1:-1]
    return [p.strip() for p in parts]


def _extension_rows(lines: list[str]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    active = False
    for line in lines:
        if line.startswith("| Extension point | Module |"):
            active = True
            continue
        if not active:
            continue
        if not line.startswith("|"):
            active = False
            continue
        cells = _cells(line)
        if len(cells) < 2 or set(cells[0]) <= set("-: "):
            continue
        rows.append((cells[0].strip("`"), cells[1].strip("`")))
    return rows


def _names_rows(lines: list[str]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    active = False
    for line in lines:
        if line.strip() == "| Module | Names |":
            active = True
            continue
        if not active:
            continue
        if not line.startswith("|"):
            active = False
            continue
        cells = _cells(line)
        if len(cells) < 2 or set(cells[0]) <= set("-: "):
            continue
        module = cells[0].strip("`")
        if module.startswith("."):
            module = CONVERSATION + module
        rows.append((module, cells[1]))
    return rows


def _entries(cell: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    in_tick = False
    i = 0
    while i < len(cell):
        ch = cell[i]
        if ch == "`":
            in_tick = not in_tick
        elif not in_tick:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0 and cell.startswith(", ", i):
                parts.append(cell[start:i])
                start = i + 2
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        i += 1
    parts.append(cell[start:])
    names: list[str] = []
    for part in parts:
        m = re.match(r"\s*`([A-Za-z_][A-Za-z0-9_]*)", part)
        if m:
            names.append(m.group(1))
    return names


def _module_all(module: str) -> list[str] | None:
    base = SRC.joinpath(*module.split("."))
    for path in (base / "__init__.py", base.with_suffix(".py")):
        if path.is_file():
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, ast.AnnAssign):
                    targets = [node.target]
                else:
                    continue
                if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets) and node.value:
                    return list(ast.literal_eval(node.value))
            return None
    return None


def _violations(text: str) -> list[str]:
    out: list[str] = []
    ext = _extension_rows(_section(text, "Protocols / Extension Points"))
    names = _names_rows(_section(text, "Public API"))
    if not ext:
        out.append("no extension point rows found")
    if not names:
        out.append("no Module / Names rows found")
    for module in [m for _, m in ext] + [m for m, _ in names]:
        if any(part.startswith("_") for part in module.split(".")):
            out.append(f"private module: {module}")
    for module, cell in names:
        exported = _module_all(module)
        if exported is None:
            out.append(f"{module}: module or __all__ not found")
            continue
        for name in _entries(cell):
            if name not in exported:
                out.append(f"{module}.{name}")
    return out


def test_readme_public_names_match_all() -> None:
    assert _violations(README.read_text(encoding="utf-8")) == []


def test_violations_reports_name_outside_all() -> None:
    text = README.read_text(encoding="utf-8")
    module, cell = _names_rows(_section(text, "Public API"))[0]
    row = next(line for line in text.splitlines() if cell in line)
    changed = text.replace(row, row.replace(cell, cell + ", `not_in_all_xyz`", 1), 1)
    assert any(v.endswith(".not_in_all_xyz") for v in _violations(changed))


def test_violations_reports_private_extension_module() -> None:
    text = README.read_text(encoding="utf-8")
    name, module = _extension_rows(_section(text, "Protocols / Extension Points"))[0]
    row = next(line for line in text.splitlines() if line.startswith(f"| `{name}` | `{module}`"))
    changed = text.replace(row, row.replace(f"`{module}`", "`mltgnt.daemon._runner`", 1), 1)
    assert any("mltgnt.daemon._runner" in v for v in _violations(changed))


def test_violations_reports_missing_tables() -> None:
    text = README.read_text(encoding="utf-8").replace("## Public API\n", "## Renamed\n", 1)
    assert _violations(text)
