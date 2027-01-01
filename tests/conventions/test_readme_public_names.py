"""README "Public API" and extension point tables name only public modules and ``__all__`` names."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
README = ROOT / "README.md"
LLMS = ROOT / "llms.txt"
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


def _names_rows(lines: list[str], header: str = "| Module | Names |") -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    active = False
    for line in lines:
        if line.strip() == header:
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


INTERNAL_HEADER = "| Module | Internal names |"


def _internal_rows(text: str) -> list[tuple[str, str]]:
    return _names_rows(_section(text, "Public API"), INTERNAL_HEADER)


def _listed(text: str) -> dict[str, list[str]]:
    """Entries per module from the Names and Internal names tables."""
    out: dict[str, list[str]] = {}
    lines = _section(text, "Public API")
    for header in ("| Module | Names |", INTERNAL_HEADER):
        for module, cell in _names_rows(lines, header):
            out.setdefault(module, []).extend(_entries(cell))
    return out


def _all_violations(text: str) -> list[str]:
    out: list[str] = []
    for module, entries in _listed(text).items():
        exported = _module_all(module)
        if exported is None:
            out.append(f"{module}: module or __all__ not found")
        elif sorted(entries) != sorted(exported):
            missing = sorted(set(exported) - set(entries))
            extra = sorted(set(entries) - set(exported))
            dup = sorted({n for n in entries if entries.count(n) > 1})
            out.append(f"{module}: missing {missing}, extra {extra}, duplicate {dup}")
    return out


def _readme_public_modules(text: str) -> set[str]:
    for line in _section(text, "Public API Stability"):
        if line.startswith("- Public modules"):
            return set(re.findall(r"`([^`]+)`", line.split("):", 1)[1]))
    return set()


def _llms_public_modules(text: str) -> set[str]:
    out: set[str] = set()
    for line in _section(text, "Public modules"):
        m = re.match(r"- `([^`]+)`$", line)
        if m:
            out.add(m.group(1))
    return out


def _module_list_violations(readme: str, llms: str) -> list[str]:
    out: list[str] = []
    stability = _readme_public_modules(readme)
    listed = _llms_public_modules(llms)
    tables = {m for m, _ in _names_rows(_section(readme, "Public API"))}
    expected = tables | {"mltgnt", "mltgnt.agent"}
    if not stability:
        out.append("no Public modules bullet in README")
    if not listed:
        out.append("no modules under llms.txt Public modules")
    if stability != listed:
        out.append(f"README vs llms.txt: {sorted(stability ^ listed)}")
    if stability != expected:
        out.append(f"README list vs Names tables: {sorted(stability ^ expected)}")
    return out


def test_names_and_internal_names_equal_all() -> None:
    text = README.read_text(encoding="utf-8")
    assert _internal_rows(text)
    assert _all_violations(text) == []


def test_all_violations_reports_unlisted_name() -> None:
    text = README.read_text(encoding="utf-8")
    module, cell = _internal_rows(text)[0]
    name = _entries(cell)[0]
    row = next(line for line in text.splitlines() if cell in line)
    changed = text.replace(row, row.replace(f"`{name}`", "`renamed_xyz`", 1), 1)
    assert any(v.startswith(module) for v in _all_violations(changed))


def test_all_violations_reports_name_listed_twice() -> None:
    text = README.read_text(encoding="utf-8")
    _, cell = _internal_rows(text)[0]
    row = next(line for line in text.splitlines() if cell in line)
    changed = text.replace(row, row.replace(cell, cell + ", `" + _entries(cell)[0] + "`", 1), 1)
    assert any("duplicate" in v for v in _all_violations(changed))


def test_public_module_lists_agree() -> None:
    readme = README.read_text(encoding="utf-8")
    llms = LLMS.read_text(encoding="utf-8")
    assert _module_list_violations(readme, llms) == []


def test_module_list_violations_reports_llms_difference() -> None:
    readme = README.read_text(encoding="utf-8")
    llms = LLMS.read_text(encoding="utf-8").replace("- `mltgnt.ask`\n", "", 1)
    assert any("README vs llms.txt" in v for v in _module_list_violations(readme, llms))


def test_module_list_violations_reports_module_missing_from_readme_bullet() -> None:
    readme = README.read_text(encoding="utf-8").replace("`mltgnt.daemon`, ", "", 1)
    llms = LLMS.read_text(encoding="utf-8")
    assert any("README list vs Names tables" in v for v in _module_list_violations(readme, llms))
