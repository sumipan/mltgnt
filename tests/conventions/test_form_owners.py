"""Convention: conversation ids and LLM-facing forms have single owners (Issue #9949)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_LEDGER_FILE = Path(__file__).resolve().parent / "known_form_owner_exceptions.txt"
_SRC_GLOB = "src/mltgnt"

_OWNERS: dict[str, str] = {
    "id": "mltgnt.interfaces.id_map",
    "status": "mltgnt.skill.signals",
    "rationale": "mltgnt.skill.models",
    "plan": "mltgnt.agent.plan",
    "substitution": "mltgnt.skill.runner",
    "upstream": "mltgnt.skill.runner",
    "context": "mltgnt.skill.context",
}

_OWNER_FILES: dict[str, str] = {
    "id": "src/mltgnt/interfaces/id_map.py",
    "status": "src/mltgnt/skill/signals.py",
    "rationale": "src/mltgnt/skill/models.py",
    "plan": "src/mltgnt/agent/plan.py",
    "substitution": "src/mltgnt/skill/runner.py",
    "upstream": "src/mltgnt/skill/runner.py",
    "context": "src/mltgnt/skill/context.py",
}

_ID_METHODS = frozenset(
    {"split", "rsplit", "partition", "rpartition", "startswith", "endswith", "find", "index"}
)
_ID_NAME_PARTS = ("conversation_id", "message_id", "post_id", "thread_key", "storage_key")
_PLAN_SNIPPET = "Decompose the following task"
_UPSTREAM_HEADING = "## Upstream output"
_CONTEXT_HEADINGS = ("### knowledge", "### Memory (tail)")
_RATIONALE_KIND_PREFIXES = (
    "slash:",
    "literal:",
    "trigger:",
    "llm:",
    "agentic:",
    "agentic-ambiguous:",
)
_SUBSTITUTE_METHODS = frozenset({"substitute", "safe_substitute"})
_RE_COMPILED_NAMES = frozenset(
    {"compile", "search", "match", "fullmatch", "sub", "split", "findall", "finditer"}
)


def _value_name(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _is_id_name(name: str) -> bool:
    return any(part in name for part in _ID_NAME_PARTS)


def _is_space_name(name: str) -> bool:
    return any(part in ("space", "channel", "room") for part in name.split("_"))


def _is_media_id_name(name: str) -> bool:
    if any(part in name for part in ("event_id", "message_id", "post_id")):
        return True
    return any(part in ("ts", "thread", "native") for part in name.split("_"))


def _docstring_line_numbers(tree: ast.AST) -> set[int]:
    lines: set[int] = set()

    def _mark_string(node: ast.Constant) -> None:
        if not isinstance(node.value, str):
            return
        end = node.end_lineno or node.lineno
        lines.update(range(node.lineno, end + 1))

    if isinstance(tree, ast.Module) and (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
    ):
        _mark_string(tree.body[0].value)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        ):
            _mark_string(node.body[0].value)
    return lines


def _constant_string(node: ast.AST, doc_lines: set[int]) -> str | None:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return None
    if node.lineno in doc_lines:
        return None
    return node.value


def _re_substitution_pattern(value: str) -> bool:
    if "\\$" not in value:
        return False
    return bool(re.search(r"(ARGUMENTS|\(\\w\+\)|\\w\+|\(\\d\+\|\\w\+\))", value))


def _fstring_space_colon_media(joined: ast.JoinedStr) -> bool:
    values = joined.values
    for index in range(len(values) - 2):
        left, middle, right = values[index : index + 3]
        if not isinstance(middle, ast.Constant) or not isinstance(middle.value, str):
            continue
        if ":" not in middle.value:
            continue
        if not isinstance(left, ast.FormattedValue) or not isinstance(right, ast.FormattedValue):
            continue
        left_name = _value_name(left.value)
        right_name = _value_name(right.value)
        if left_name and right_name and _is_space_name(left_name) and _is_media_id_name(right_name):
            return True
    return False


class _FormScan(ast.NodeVisitor):
    def __init__(self, *, rel_path: str, doc_lines: set[int]) -> None:
        self.rel_path = rel_path
        self.doc_lines = doc_lines
        self.class_stack: list[str] = []
        self.func_stack: list[str] = []
        self.module_level_target: str | None = None
        self.hits: list[tuple[int, str, str]] = []

    def _skip(self, form: str) -> bool:
        return _OWNER_FILES.get(form) == self.rel_path

    def _scope_key(self, module_level_name: str | None = None) -> str:
        if module_level_name is not None:
            return module_level_name
        if self.module_level_target is not None:
            return self.module_level_target
        if self.class_stack and self.func_stack:
            return f"{self.class_stack[-1]}.{self.func_stack[-1]}"
        if self.func_stack:
            return self.func_stack[-1]
        return "<module>"

    def _record(self, lineno: int, form: str, scope_name: str | None = None) -> None:
        if self._skip(form):
            return
        key_name = self._scope_key(scope_name)
        entry = (lineno, form, key_name)
        if entry not in self.hits:
            self.hits.append(entry)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_stack.append(node.name)
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.func_stack.append(node.name)
        self.generic_visit(node)
        self.func_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.func_stack.append(node.name)
        self.generic_visit(node)
        self.func_stack.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        prev_target = self.module_level_target
        if (
            len(self.func_stack) == 0
            and len(self.class_stack) == 0
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            self.module_level_target = node.targets[0].id
        self.generic_visit(node)
        self.module_level_target = prev_target

    def visit_Constant(self, node: ast.Constant) -> None:
        value = _constant_string(node, self.doc_lines)
        if value is None:
            return
        if not self._skip("status") and value.startswith("PIPELINE_STATUS"):
            self._record(node.lineno, "status")
        if not self._skip("plan") and _PLAN_SNIPPET in value:
            self._record(node.lineno, "plan")
        if not self._skip("upstream") and _UPSTREAM_HEADING in value:
            self._record(node.lineno, "upstream")
        if not self._skip("context") and any(part in value for part in _CONTEXT_HEADINGS):
            self._record(node.lineno, "context")
        if not self._skip("rationale") and any(value.startswith(prefix) for prefix in _RATIONALE_KIND_PREFIXES):
            self._record(node.lineno, "rationale")

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        if node.lineno in self.doc_lines:
            self.generic_visit(node)
            return
        if not self._skip("id") and _fstring_space_colon_media(node):
            self._record(node.lineno, "id")
        if not self._skip("rationale"):
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str) and any(
                    part.value.startswith(prefix) for prefix in _RATIONALE_KIND_PREFIXES
                ):
                    self._record(node.lineno, "rationale")
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        left = node.left
        for op, right in zip(node.ops, node.comparators, strict=True):
            if not isinstance(op, (ast.In, ast.NotIn)):
                continue
            for expr in (left, right):
                name = _value_name(expr)
                if name and _is_id_name(name):
                    other = right if expr is left else left
                    if (
                        isinstance(other, ast.Constant)
                        and other.value == ":"
                        and not self._skip("id")
                    ):
                        self._record(node.lineno, "id")
                    if (
                        name
                        and "rationale" in name
                        and not self._skip("rationale")
                        and isinstance(other, ast.Constant)
                        and other.value == ":"
                    ):
                        self._record(node.lineno, "rationale")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr in _ID_METHODS:
                name = _value_name(func.value)
                if name and _is_id_name(name) and not self._skip("id"):
                    self._record(node.lineno, "id")
                if name and "rationale" in name and not self._skip("rationale"):
                    self._record(node.lineno, "rationale")
            if func.attr in _SUBSTITUTE_METHODS and not self._skip("substitution"):
                self._record(node.lineno, "substitution")
            if (
                isinstance(func.value, ast.Name)
                and func.value.id == "re"
                and func.attr in _RE_COMPILED_NAMES
                and node.args
                and not self._skip("substitution")
            ):
                first = node.args[0]
                if (
                    isinstance(first, ast.Constant)
                    and isinstance(first.value, str)
                    and _re_substitution_pattern(first.value)
                ):
                    self._record(node.lineno, "substitution")
        elif isinstance(func, ast.Name) and func.id == "Template" and not self._skip("substitution"):
            self._record(node.lineno, "substitution")
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        if self._skip("substitution"):
            return
        for alias in node.names:
            if alias.name == "string":
                self._record(node.lineno, "substitution", scope_name=self._scope_key())

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if self._skip("substitution") or node.module != "string":
            return
        if any(alias.name == "Template" for alias in node.names):
            self._record(node.lineno, "substitution", scope_name=self._scope_key())


def _scan_file(path: Path, root: Path) -> list[tuple[int, str, str]]:
    rel = path.relative_to(root).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    doc_lines = _docstring_line_numbers(tree)
    scanner = _FormScan(rel_path=rel, doc_lines=doc_lines)
    scanner.visit(tree)
    return scanner.hits


def _violations(root: Path) -> dict[str, list[str]]:
    src_root = root / _SRC_GLOB
    if not src_root.is_dir():
        return {}
    grouped: dict[str, list[str]] = {}
    for path in sorted(src_root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        for lineno, form, scope_name in _scan_file(path, root):
            owner = _OWNERS[form]
            key = f"{rel}::{scope_name}"
            detail = f"{lineno}: {form} (owner: {owner})"
            grouped.setdefault(key, []).append(detail)
    for key in grouped:
        grouped[key].sort()
    return grouped


def _read_ledger(path: Path) -> set[str]:
    keys: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        keys.add(line.split("#", 1)[0].strip())
    return keys


def _report(root: Path, ledger: Path) -> str:
    measured = set(_violations(root))
    known = _read_ledger(ledger)
    parts: list[str] = []
    unlisted = sorted(measured - known)
    if unlisted:
        parts.append("unlisted form-owner violations (fix src or add a justified ledger line):")
        for key in unlisted:
            parts.append(f"  {key}")
            for detail in _violations(root)[key]:
                parts.append(f"    {detail}")
    stale = sorted(known - measured)
    if stale:
        parts.append("stale (remove this ledger line):")
        for key in stale:
            parts.append(f"  {key}")
    return "\n".join(parts)


def test_form_owner_matches_ledger() -> None:
    """Issue #9949 AC1."""
    report = _report(REPO_ROOT, _LEDGER_FILE)
    assert report == "", report


@pytest.mark.parametrize(
  ("snippet", "expected_form"),
  [
      ('return f"{space}:{ts}"', "id"),
      ('return conversation_id.partition(":")', "id"),
      ('return ":" in turn.message_id', "id"),
  ],
)
def test_form_owner_reports_id_outside_owner(snippet: str, expected_form: str, tmp_path: Path) -> None:
    """Issue #9949 AC2."""
    root = _tiny_repo(
        tmp_path,
        module_body=f"def outside():\n    {snippet}\n",
        owner_modules=(),
        ledger_text="# empty\n",
    )
    report = _report(root, root / "tests" / "conventions" / "known_form_owner_exceptions.txt")
    assert "unlisted" in report
    assert expected_form in report
    assert _OWNERS[expected_form] in report
    assert "outside/outside.py::outside" in report


@pytest.mark.parametrize(
    ("snippet", "expected_form"),
    [
        ('X = "PIPELINE_STATUS"', "status"),
        ('return f"literal:{name}"', "rationale"),
        (
            'return "Decompose the following task into steps"',
            "plan",
        ),
        ("return Template(body).substitute()", "substitution"),
        (r'return re.sub(r"\$(\w+)", repl, body)', "substitution"),
        ('return "\\n\\n## Upstream output\\n\\n"', "upstream"),
        ('return "### knowledge (last 1)\\n\\nhi"', "context"),
    ],
)
def test_form_owner_reports_llm_marker_outside_owner(
    snippet: str, expected_form: str, tmp_path: Path
) -> None:
    """Issue #9949 AC3."""
    body_lines = ["def outside():"]
    for line in snippet.split("\n"):
        body_lines.append(f"    {line}")
    root = _tiny_repo(
        tmp_path,
        module_body="\n".join(body_lines) + "\n",
        owner_modules=(),
        ledger_text="# empty\n",
    )
    report = _report(root, root / "tests" / "conventions" / "known_form_owner_exceptions.txt")
    assert "unlisted" in report
    assert expected_form in report
    assert _OWNERS[expected_form] in report


def test_form_owner_ledger_reports_stale_line(tmp_path: Path) -> None:
    """Issue #9949 AC4."""
    root = _tiny_repo(
        tmp_path,
        module_body=(
            'def ok_only_docstring():\n'
            '    """PIPELINE_STATUS should not be scanned."""\n'
            "    return None\n"
        ),
        owner_modules=(),
        ledger_text="src/mltgnt/outside/outside.py::ok_only_docstring  # was status\n",
        outside_imports=False,
    )
    report = _report(root, root / "tests" / "conventions" / "known_form_owner_exceptions.txt")
    assert "stale (remove this ledger line)" in report
    assert "ok_only_docstring" in report
    assert "unlisted" not in report


@pytest.mark.parametrize(
    ("owner_key", "snippet"),
    [
        ("id", 'return f"{space}:{ts}"'),
        ("status", 'return "PIPELINE_STATUS"'),
        ("rationale", 'return f"literal:{name}"'),
        ("plan", 'return "Decompose the following task into steps"'),
        ("substitution", r'return re.sub(r"\$ARGUMENTS", repl, body)'),
        ("upstream", 'return "\\n\\n## Upstream output\\n\\n"'),
        ("context", 'return "### knowledge (last 1)\\n\\nhi"'),
    ],
)
def test_form_owner_allows_form_inside_owner(
    owner_key: str, snippet: str, tmp_path: Path
) -> None:
    """Issue #9949 AC5."""
    owner_file = _OWNER_FILES[owner_key]
    module_name = Path(owner_file).stem
    rel_dir = str(Path(owner_file).parent.relative_to("src/mltgnt"))
    prefix = "import re\n\n" if owner_key == "substitution" else ""
    body = f"{prefix}def inside():\n    {snippet}\n"
    root = _tiny_repo(
        tmp_path,
        module_body=None,
        owner_modules=((rel_dir, module_name, body),),
        ledger_text="# empty\n",
    )
    report = _report(root, root / "tests" / "conventions" / "known_form_owner_exceptions.txt")
    assert report == ""


def _tiny_repo(
    tmp_path: Path,
    *,
    module_body: str | None,
    owner_modules: tuple[tuple[str, str, str], ...],
    ledger_text: str,
    outside_imports: bool = True,
) -> Path:
    root = tmp_path / "repo"
    if module_body is not None:
        outside = root / "src" / "mltgnt" / "outside"
        outside.mkdir(parents=True)
        header = ""
        if outside_imports:
            header = "import re\nfrom string import Template\n\n"
        (outside / "outside.py").write_text(header + module_body, encoding="utf-8")
    for rel_dir, module_name, body in owner_modules:
        dest_dir = root / "src" / "mltgnt" / rel_dir
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / f"{module_name}.py").write_text(body, encoding="utf-8")
    ledger = root / "tests" / "conventions" / "known_form_owner_exceptions.txt"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(ledger_text, encoding="utf-8")
    return root
