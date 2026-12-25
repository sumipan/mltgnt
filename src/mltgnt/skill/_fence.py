"""Host skill-name fence checks (private; Issue #10091)."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass, field
import re
import warnings
from pathlib import Path

from mltgnt._fence_common import (
    LedgerIssue,
    docstring_constant_ids,
    is_python_file,
    is_shebang_script,
    read_ledger,
)
from mltgnt.exceptions import ConfigError
from mltgnt.skill.loader import iter_skill_files
from mltgnt.skill.rules import fence_finding
from mltgnt.skill.schema import Finding


def check_fence(
    skills_dir: Path,
    ledger: Path,
    code_paths: list[Path],
    *,
    ledger_ref: str | None = None,
    code_refs: list[str] | None = None,
) -> list[tuple[str, Finding]]:
    """Return violations in a fixed order; raise ConfigError when inputs are missing."""
    skills_dir = Path(skills_dir)
    ledger = Path(ledger)
    ledger_label = ledger_ref if ledger_ref is not None else ledger.as_posix()
    refs = code_refs if code_refs is not None else [p.as_posix() for p in code_paths]

    if not skills_dir.is_dir():
        raise ConfigError(
            f"skills directory not found: {skills_dir}",
            hint="pass an existing skills directory as the first argument",
        )
    if not ledger.is_file():
        raise ConfigError(
            f"ledger file not found: {ledger}",
            hint="pass an existing ledger file with --ledger",
        )
    if len(code_paths) != len(refs):
        raise ConfigError(
            "code_refs length must match code_paths",
            hint="pass one code_refs entry for each code path",
        )
    for code_path in code_paths:
        if not Path(code_path).exists():
            raise ConfigError(
                f"code path not found: {code_path}",
                hint="pass existing files or directories with --code",
            )

    skill_names = _collect_skill_names(skills_dir)
    if not skill_names:
        raise ConfigError(
            f"no skills under {skills_dir}",
            hint="pass a skills directory that contains skill subdirectories with SKILL.md",
        )

    parse_findings: list[tuple[str, Finding]] = []
    composed_findings: list[tuple[str, Finding]] = []
    findings: set[tuple[str, str]] = set()

    for code_path, code_ref in zip(code_paths, refs, strict=True):
        _scan_code_root(
            Path(code_path),
            code_ref,
            skill_names,
            findings,
            parse_findings,
            composed_findings,
        )

    ledger_issues_raw, ledger_rows, ledger_pairs = read_ledger(ledger)
    ledger_issues = _ledger_issues_as_findings(ledger_issues_raw, ledger_label)

    stale_lines: list[tuple[int, tuple[str, Finding]]] = []
    for row in ledger_rows:
        if row.name not in skill_names or (row.path, row.name) not in findings:
            stale_lines.append(
                (
                    row.line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V21",
                            path=str(row.line_no),
                            message=f"stale: {row.path} {row.name}",
                        ),
                    ),
                )
            )

    ledger_issue_rows = sorted(ledger_issues + stale_lines, key=lambda item: item[0])
    unlisted = sorted(findings - ledger_pairs)
    unlisted_rows = [
        (
            ledger_label,
            fence_finding(
                "V20",
                path="",
                message=f"unlisted: {path} {skill}",
            ),
        )
        for path, skill in unlisted
    ]

    def _composed_sort_key(item: tuple[str, Finding]) -> tuple[str, int, str]:
        path, finding = item
        line = int(finding.path) if finding.path.isdigit() else 0
        return (path, line, finding.message)

    return (
        sorted(parse_findings, key=lambda item: item[0])
        + sorted(composed_findings, key=_composed_sort_key)
        + [row for _, row in ledger_issue_rows]
        + unlisted_rows
    )


def _ledger_issues_as_findings(
    issues: list[LedgerIssue],
    ledger_label: str,
) -> list[tuple[int, tuple[str, Finding]]]:
    rows: list[tuple[int, tuple[str, Finding]]] = []
    for issue in issues:
        if issue.kind == "malformed":
            rows.append(
                (
                    issue.line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V22",
                            path=str(issue.line_no),
                            message=f"malformed: {issue.body}",
                        ),
                    ),
                )
            )
        else:
            rows.append(
                (
                    issue.line_no,
                    (
                        ledger_label,
                        fence_finding(
                            "V23",
                            path=str(issue.line_no),
                            message=f"duplicate: {issue.path} {issue.name}",
                        ),
                    ),
                )
            )
    return rows


def _collect_skill_names(skills_dir: Path) -> set[str]:
    names: set[str] = set()
    for skill_file in iter_skill_files(skills_dir):
        rel = skill_file.relative_to(skills_dir)
        if len(rel.parts) != 2:
            continue
        names.add(rel.parts[0])
    return names


def _scan_code_root(
    code_path: Path,
    code_ref: str,
    skill_names: set[str],
    findings: set[tuple[str, str]],
    parse_findings: list[tuple[str, Finding]],
    composed_findings: list[tuple[str, Finding]],
) -> None:
    if code_path.is_file():
        report_path = Path(code_ref).as_posix()
        _scan_file(
            code_path,
            report_path,
            skill_names,
            findings,
            parse_findings,
            composed_findings,
        )
        return

    root = Path(code_ref)

    def walk(directory: Path, prefix: Path) -> None:
        for entry in sorted(directory.iterdir()):
            if entry.is_dir():
                if entry.name == "__pycache__" or entry.name.startswith("."):
                    continue
                walk(entry, prefix / entry.name)
            elif entry.is_file():
                report_path = (root / prefix / entry.name).as_posix()
                _scan_file(
                    entry,
                    report_path,
                    skill_names,
                    findings,
                    parse_findings,
                    composed_findings,
                )

    walk(code_path, Path())


def _scan_file(
    path: Path,
    report_path: str,
    skill_names: set[str],
    findings: set[tuple[str, str]],
    parse_findings: list[tuple[str, Finding]],
    composed_findings: list[tuple[str, Finding]],
) -> None:
    if is_python_file(path):
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning)
                tree = ast.parse(source, filename=report_path)
        except SyntaxError as exc:
            parse_findings.append(
                (
                    report_path,
                    fence_finding(
                        "V24",
                        path="",
                        message=f"cannot parse: {exc.msg}",
                    ),
                )
            )
            return
        skip_ids = docstring_constant_ids(tree)
        for lineno, description in _composed_refs(tree, skill_names):
            composed_findings.append(
                (
                    report_path,
                    fence_finding(
                        "V29",
                        path=str(lineno),
                        message=f"composed: {description}",
                    ),
                )
            )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant):
                continue
            if id(node) in skip_ids:
                continue
            value = node.value
            if not isinstance(value, str):
                continue
            for skill in skill_names:
                if _python_string_refs_skill(value, skill):
                    findings.add((report_path, skill))
        return

    if not is_shebang_script(path):
        return

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    for skill in skill_names:
        if _text_refs_skill(text, skill):
            findings.add((report_path, skill))


_PATH_JOIN_CALLEE_NAMES = frozenset(
    {"join", "Path", "PurePath", "PosixPath", "joinpath"}
)


def _composed_refs(
    tree: ast.Module,
    skill_names: set[str],
) -> list[tuple[int, str]]:
    """Return (line, description) for composed skill path/name violations."""
    skip_ids = docstring_constant_ids(tree)
    seen: set[tuple[int, str]] = set()
    ordered: list[tuple[int, str]] = []

    def add(lineno: int, description: str) -> None:
        key = (lineno, description)
        if key not in seen:
            seen.add(key)
            ordered.append(key)

    collector = _ComposedScopeCollector(skill_names, skip_ids, add)
    collector.visit_module(tree)
    return sorted(ordered, key=lambda item: (item[0], item[1]))


class _ComposedScopeCollector:
    """Walk a module or function body for form A/B composed references."""

    def __init__(
        self,
        skill_names: set[str],
        skip_ids: set[int],
        add: Callable[[int, str], None],
        *,
        assignments: dict[str, list[ast.expr]] | None = None,
        param_names: set[str] | None = None,
    ) -> None:
        self._skill_names = skill_names
        self._skip_ids = skip_ids
        self._add = add
        self._assignments = assignments if assignments is not None else {}
        self._param_names = param_names if param_names is not None else set()

    def visit_module(self, tree: ast.Module) -> None:
        module_assignments: dict[str, list[ast.expr]] = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                self._visit_function(node)
            elif isinstance(node, ast.ClassDef):
                self._visit_class(node)
            else:
                self._visit_statement(node, module_assignments)

        self._assignments = module_assignments
        self._run_form_b_pipeline(tree.body, module_assignments)

    def _visit_class(self, node: ast.ClassDef) -> None:
        for deco in node.decorator_list:
            self._check_expr(deco)
        for base in node.bases:
            self._check_expr(base)
        for keyword in node.keywords:
            self._check_expr(keyword.value)
        class_assignments: dict[str, list[ast.expr]] = {}
        nested_functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        nested_classes: list[ast.ClassDef] = []
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                nested_functions.append(stmt)
            elif isinstance(stmt, ast.ClassDef):
                nested_classes.append(stmt)
            else:
                self._visit_statement(stmt, class_assignments)
        child = _ComposedScopeCollector(
            self._skill_names,
            self._skip_ids,
            self._add,
            assignments=class_assignments,
            param_names=self._param_names,
        )
        child._run_form_b_pipeline(node.body, class_assignments)
        for nested in nested_functions:
            child._visit_function(nested)
        for nested_class in nested_classes:
            child._visit_class(nested_class)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for deco in node.decorator_list:
            self._check_expr(deco)
        for default in node.args.defaults:
            self._check_expr(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self._check_expr(kw_default)
        params = {arg.arg for arg in node.args.posonlyargs}
        params.update(arg.arg for arg in node.args.args)
        params.update(arg.arg for arg in node.args.kwonlyargs)
        if node.args.vararg is not None:
            params.add(node.args.vararg.arg)
        if node.args.kwarg is not None:
            params.add(node.args.kwarg.arg)
        fn_assignments: dict[str, list[ast.expr]] = {}
        nested_functions: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                nested_functions.append(stmt)
            else:
                self._visit_statement(stmt, fn_assignments)
        child = _ComposedScopeCollector(
            self._skill_names,
            self._skip_ids,
            self._add,
            assignments=fn_assignments,
            param_names=params,
        )
        child._run_form_b_pipeline(node.body, fn_assignments)
        for nested in nested_functions:
            child._visit_function(nested)

    def _record_assignment_targets(
        self,
        target: ast.expr,
        value: ast.expr,
        assignments: dict[str, list[ast.expr]],
    ) -> None:
        if isinstance(target, ast.Name):
            assignments.setdefault(target.id, []).append(value)
        elif isinstance(target, ast.Starred):
            self._record_assignment_targets(target.value, value, assignments)
        elif isinstance(target, ast.Tuple | ast.List):
            for elt in target.elts:
                self._record_assignment_targets(elt, value, assignments)

    def _record_stmt_assignments(
        self,
        stmt: ast.stmt,
        assignments: dict[str, list[ast.expr]],
    ) -> None:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                self._record_assignment_targets(target, stmt.value, assignments)
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                self._record_assignment_targets(stmt.target, stmt.value, assignments)
        elif isinstance(stmt, ast.AugAssign):
            self._record_assignment_targets(stmt.target, stmt.value, assignments)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._record_assignment_targets(stmt.target, stmt.iter, assignments)

    def _visit_statement(
        self,
        stmt: ast.stmt,
        assignments: dict[str, list[ast.expr]],
    ) -> None:
        self._record_stmt_assignments(stmt, assignments)
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            self._visit_function(stmt)
            return
        if isinstance(stmt, ast.ClassDef):
            self._visit_class(stmt)
            return

        def on_expr(expr: ast.expr) -> None:
            self._check_expr(expr)

        def descend(stmts: list[ast.stmt]) -> None:
            self._visit_stmt_list(stmts, assignments)

        self._traverse_stmt_structure(stmt, on_expr, descend)

    def _traverse_stmt_structure(
        self,
        stmt: ast.stmt,
        on_expr: Callable[[ast.expr], None],
        descend: Callable[[list[ast.stmt]], None],
    ) -> None:
        stmt_value = _stmt_value_for_expr_walk(stmt)
        if stmt_value is not None:
            on_expr(stmt_value)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                on_expr(target)
        elif isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                on_expr(stmt.exc)
            if stmt.cause is not None:
                on_expr(stmt.cause)
        elif isinstance(stmt, ast.Assert):
            on_expr(stmt.test)
            if stmt.msg is not None:
                on_expr(stmt.msg)
        elif isinstance(stmt, (ast.If, ast.While)):
            on_expr(stmt.test)
            descend(stmt.body)
            descend(stmt.orelse)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            on_expr(stmt.iter)
            descend(stmt.body)
            descend(stmt.orelse)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                on_expr(item.context_expr)
            descend(stmt.body)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            descend(stmt.body)
            for handler in stmt.handlers:
                if handler.type is not None:
                    on_expr(handler.type)
                descend(handler.body)
            descend(stmt.orelse)
            descend(stmt.finalbody)
        elif isinstance(stmt, ast.Match):
            on_expr(stmt.subject)
            for case in stmt.cases:
                if case.guard is not None:
                    on_expr(case.guard)
                for node in ast.walk(case.pattern):
                    if isinstance(node, ast.MatchValue):
                        on_expr(node.value)
                descend(case.body)

    def _visit_stmt_list(
        self,
        stmts: list[ast.stmt],
        assignments: dict[str, list[ast.expr]],
    ) -> None:
        for inner in stmts:
            if isinstance(inner, ast.ExceptHandler):
                self._visit_stmt_list(inner.body, assignments)
            else:
                self._visit_statement(inner, assignments)

    def _check_expr(self, node: ast.expr) -> None:
        if id(node) in self._skip_ids:
            return
        if self._form_a_path(node):
            self._add(node.lineno, "skill path")
        self._check_expr_children(node)

    def _check_expr_children(self, node: ast.expr) -> None:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            current: ast.expr = node
            while isinstance(current, ast.BinOp) and isinstance(current.op, ast.Add):
                self._check_expr_children(current.right)
                current = current.left
            self._check_expr(current)
            return
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self._check_expr(child)
            elif isinstance(child, ast.keyword):
                self._check_expr(child.value)
            elif isinstance(child, ast.comprehension):
                self._check_expr(child.iter)
                for if_expr in child.ifs:
                    self._check_expr(if_expr)
            elif isinstance(child, ast.arguments):
                for default in child.defaults:
                    self._check_expr(default)
                for kw_default in child.kw_defaults:
                    if kw_default is not None:
                        self._check_expr(kw_default)

    def _form_a_path(self, node: ast.expr) -> bool:
        if self._div_chain_is_composed_path(node):
            return True
        if isinstance(node, ast.Call) and self._call_is_composed_path(node):
            return True
        return bool(self._string_build_is_composed_path(node))

    def _div_chain_is_composed_path(self, node: ast.expr) -> bool:
        parts = _flatten_div_chain(node)
        if len(parts) < 4:
            return False
        for index in range(len(parts) - 2):
            if not _is_skills_segment(parts[index]):
                continue
            name_part = parts[index + 1]
            if isinstance(name_part, ast.Constant):
                continue
            if index + 2 >= len(parts):
                continue
            return True
        return False

    def _call_is_composed_path(self, node: ast.Call) -> bool:
        callee = _call_callee_name(node.func)
        if callee not in _PATH_JOIN_CALLEE_NAMES:
            return False
        args = list(node.args)
        if len(args) < 3:
            return False
        for index in range(len(args) - 2):
            if not _is_skills_segment(args[index]):
                continue
            name_part = args[index + 1]
            if isinstance(name_part, ast.Constant):
                continue
            if index + 2 >= len(args):
                continue
            return True
        return False

    def _string_build_is_composed_path(self, node: ast.expr) -> bool:
        segments = _flatten_string_segments(node)
        if segments is None or len(segments) < 3:
            return False
        for index in range(len(segments) - 2):
            const_part, dynamic_part = segments[index], segments[index + 1]
            if not isinstance(const_part, str):
                continue
            normalized = const_part.replace("\\", "/")
            if not normalized.endswith("skills/"):
                continue
            if isinstance(dynamic_part, str):
                continue
            for later in segments[index + 2 :]:
                if isinstance(later, str) and "/" in later.replace("\\", "/"):
                    return True
        return False

    def _run_form_b_pipeline(
        self,
        body: list[ast.stmt],
        assignments: dict[str, list[ast.expr]],
    ) -> None:
        env = _single_assign_env(assignments, self._param_names)
        fold_caches = _StringFoldCaches()
        form_b_nodes = self._collect_form_b_nodes(
            body, assignments, env, fold_caches
        )
        self._emit_form_b(form_b_nodes, env, fold_caches)

    def _collect_form_b_nodes(
        self,
        body: list[ast.stmt],
        assignments: dict[str, list[ast.expr]],
        env: dict[str, ast.expr],
        fold_caches: _StringFoldCaches,
    ) -> list[ast.expr]:
        candidates: list[ast.expr] = []

        def add_form_b_from_expr(expr: ast.expr) -> None:
            if id(expr) not in self._skip_ids:
                candidates.extend(
                    _form_b_candidates(expr, env, self._skill_names, fold_caches)
                )

        def walk_stmt(stmt: ast.stmt) -> None:
            if isinstance(
                stmt,
                ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
            ):
                return

            def on_expr(expr: ast.expr) -> None:
                add_form_b_from_expr(expr)

            def descend(stmts: list[ast.stmt]) -> None:
                for inner in stmts:
                    if isinstance(inner, ast.ExceptHandler):
                        descend(inner.body)
                    else:
                        walk_stmt(inner)

            self._traverse_stmt_structure(stmt, on_expr, descend)

        for stmt in body:
            if isinstance(
                stmt,
                ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
            ):
                continue
            walk_stmt(stmt)

        return _outermost_nodes(candidates, env, self._skill_names, fold_caches)

    def _emit_form_b(
        self,
        nodes: list[ast.expr],
        env: dict[str, ast.expr],
        fold_caches: _StringFoldCaches,
    ) -> None:
        for node in nodes:
            if id(node) in self._skip_ids:
                continue
            for skill in sorted(self._skill_names):
                folded = _try_fold_string_expr(
                    node,
                    env,
                    max_fold_len=_MAX_FOLD_LEN,
                    name_cache=fold_caches.name_cache,
                    node_cache=fold_caches.node_cache,
                    contains_name_cache=fold_caches.contains_name_cache,
                )
                if folded is not None and _python_string_refs_skill(folded, skill):
                    if isinstance(node, ast.Constant) and node.value == skill:
                        continue
                    self._add(node.lineno, f"skill name {skill}")


def _stmt_value_for_expr_walk(stmt: ast.stmt) -> ast.expr | None:
    if isinstance(stmt, ast.Assign):
        return stmt.value
    if isinstance(stmt, ast.AnnAssign):
        return stmt.value
    if isinstance(stmt, ast.AugAssign):
        return stmt.value
    if isinstance(stmt, ast.Expr):
        return stmt.value
    if isinstance(stmt, ast.Return):
        return stmt.value
    return None


def _flatten_div_chain(node: ast.expr) -> list[ast.expr]:
    parts: list[ast.expr] = []
    current = node
    while isinstance(current, ast.BinOp) and isinstance(current.op, ast.Div):
        parts.append(current.right)
        current = current.left
    parts.append(current)
    parts.reverse()
    return parts


def _is_skills_segment(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value == "skills"


def _call_callee_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


_StringSegment = str | ast.expr


def _flatten_string_segments(node: ast.expr) -> list[_StringSegment] | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        parts: list[_StringSegment] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                if parts and isinstance(parts[-1], str):
                    parts[-1] += value.value
                else:
                    parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                parts.append(value.value)
            else:
                return None
        return parts
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        leaves: list[ast.expr] = []
        current: ast.expr = node
        while isinstance(current, ast.BinOp) and isinstance(current.op, ast.Add):
            leaves.append(current.right)
            current = current.left
        leaves.append(current)
        leaves.reverse()
        add_parts: list[_StringSegment] = []
        for leaf in leaves:
            if isinstance(leaf, ast.Constant) and isinstance(leaf.value, str):
                if add_parts and isinstance(add_parts[-1], str):
                    add_parts[-1] += leaf.value
                else:
                    add_parts.append(leaf.value)
            elif isinstance(leaf, ast.BinOp) and isinstance(leaf.op, ast.Add) or isinstance(leaf, ast.JoinedStr):
                nested = _flatten_string_segments(leaf)
                if nested is None:
                    return None
                if (
                    add_parts
                    and isinstance(add_parts[-1], str)
                    and nested
                    and isinstance(nested[0], str)
                ):
                    add_parts[-1] += nested[0]
                    add_parts.extend(nested[1:])
                else:
                    add_parts.extend(nested)
            else:
                add_parts.append(leaf)
        return add_parts
    return [node]


def _single_assign_env(
    assignments: dict[str, list[ast.expr]],
    param_names: set[str],
) -> dict[str, ast.expr]:
    env: dict[str, ast.expr] = {}
    for name, values in assignments.items():
        if name in param_names or len(values) != 1:
            continue
        env[name] = values[0]
    return env


_MAX_FOLD_LEN = 4096


@dataclass
class _StringFoldCaches:
    node_cache: dict[int, str | None] = field(default_factory=dict)
    name_cache: dict[str, str | None] = field(default_factory=dict)
    contains_name_cache: dict[int, bool] = field(default_factory=dict)


def _subtree_contains_name(
    node: ast.AST,
    contains_name_cache: dict[int, bool],
) -> bool:
    nid = id(node)
    if nid in contains_name_cache:
        return contains_name_cache[nid]
    if isinstance(node, ast.Name):
        contains_name_cache[nid] = True
        return True
    for child in ast.iter_child_nodes(node):
        if _subtree_contains_name(child, contains_name_cache):
            contains_name_cache[nid] = True
            return True
    contains_name_cache[nid] = False
    return False


def _fold_child_depth(
    node: ast.expr,
    contains_name_cache: dict[int, bool],
) -> int:
    return 1 if _subtree_contains_name(node, contains_name_cache) else 0


def _fold_len_ok(value: str, max_fold_len: int) -> bool:
    return len(value) <= max_fold_len


def _try_fold_string_expr(
    node: ast.expr,
    env: dict[str, ast.expr],
    *,
    depth: int = 0,
    max_fold_len: int,
    name_cache: dict[str, str | None] | None = None,
    node_cache: dict[int, str | None] | None = None,
    contains_name_cache: dict[int, bool] | None = None,
) -> str | None:
    if depth > 32:
        return None
    if node_cache is None:
        node_cache = {}
    if name_cache is None:
        name_cache = {}
    if contains_name_cache is None:
        contains_name_cache = {}
    cached = node_cache.get(id(node))
    if cached is not None or id(node) in node_cache:
        return cached
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if not _fold_len_ok(node.value, max_fold_len):
            node_cache[id(node)] = None
            return None
        node_cache[id(node)] = node.value
        return node.value
    if isinstance(node, ast.Name):
        if node.id in name_cache:
            return name_cache[node.id]
        if node.id not in env:
            name_cache[node.id] = None
            return None
        name_cache[node.id] = None
        result = _try_fold_string_expr(
            env[node.id],
            env,
            depth=depth + 1,
            max_fold_len=max_fold_len,
            name_cache=name_cache,
            node_cache=node_cache,
            contains_name_cache=contains_name_cache,
        )
        name_cache[node.id] = result
        return result
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        delta = max(
            _fold_child_depth(node.left, contains_name_cache),
            _fold_child_depth(node.right, contains_name_cache),
        )
        left = _try_fold_string_expr(
            node.left,
            env,
            depth=depth + delta,
            max_fold_len=max_fold_len,
            name_cache=name_cache,
            node_cache=node_cache,
            contains_name_cache=contains_name_cache,
        )
        right = _try_fold_string_expr(
            node.right,
            env,
            depth=depth + delta,
            max_fold_len=max_fold_len,
            name_cache=name_cache,
            node_cache=node_cache,
            contains_name_cache=contains_name_cache,
        )
        if left is None or right is None:
            node_cache[id(node)] = None
            return None
        if len(left) + len(right) > max_fold_len:
            node_cache[id(node)] = None
            return None
        folded = left + right
        node_cache[id(node)] = folded
        return folded
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                child_depth = _fold_child_depth(value.value, contains_name_cache)
                folded_part = _try_fold_string_expr(
                    value.value,
                    env,
                    depth=depth + child_depth,
                    max_fold_len=max_fold_len,
                    name_cache=name_cache,
                    node_cache=node_cache,
                    contains_name_cache=contains_name_cache,
                )
                if folded_part is None:
                    node_cache[id(node)] = None
                    return None
                parts.append(folded_part)
            else:
                node_cache[id(node)] = None
                return None
        result = "".join(parts)
        if not _fold_len_ok(result, max_fold_len):
            node_cache[id(node)] = None
            return None
        node_cache[id(node)] = result
        return result
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, str)
        and len(node.args) == 1
        and isinstance(node.args[0], ast.List | ast.Tuple)
    ):
        sep = node.func.value.value
        items: list[str] = []
        total = 0
        for elt in node.args[0].elts:
            child_depth = _fold_child_depth(elt, contains_name_cache)
            folded_item = _try_fold_string_expr(
                elt,
                env,
                depth=depth + child_depth,
                max_fold_len=max_fold_len,
                name_cache=name_cache,
                node_cache=node_cache,
                contains_name_cache=contains_name_cache,
            )
            if folded_item is None:
                node_cache[id(node)] = None
                return None
            total += len(folded_item)
            if total > max_fold_len:
                node_cache[id(node)] = None
                return None
            items.append(folded_item)
        result = sep.join(items)
        if not _fold_len_ok(result, max_fold_len):
            node_cache[id(node)] = None
            return None
        node_cache[id(node)] = result
        return result
    node_cache[id(node)] = None
    return None


def _collect_add_chain_nodes(node: ast.expr) -> list[ast.expr]:
    nodes: list[ast.expr] = []
    current: ast.expr = node
    while isinstance(current, ast.BinOp) and isinstance(current.op, ast.Add):
        nodes.append(current)
        current = current.left
    nodes.append(current)
    nodes.reverse()
    return nodes


def _form_b_candidates(
    node: ast.expr,
    env: dict[str, ast.expr],
    skill_names: set[str],
    fold_caches: _StringFoldCaches,
) -> list[ast.expr]:
    if isinstance(node, ast.Name):
        return []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return []
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        chain = _collect_add_chain_nodes(node)
        out: list[ast.expr] = []
        for sub in chain:
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
                operand = sub.right
            elif isinstance(sub, ast.Name) or isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                continue
            else:
                operand = sub
            out.extend(_form_b_candidates(operand, env, skill_names, fold_caches))
        for sub in chain:
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Add):
                operand = sub.right
            elif isinstance(sub, ast.Name) or isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                continue
            else:
                operand = sub
            if _expr_might_fold_to_skill(operand, env, skill_names, fold_caches):
                out.insert(0, operand)
        if len(chain) <= 128 and _expr_might_fold_to_skill(
            node, env, skill_names, fold_caches
        ):
            out.insert(0, node)
        return out
    child_out: list[ast.expr] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.expr):
            child_out.extend(_form_b_candidates(child, env, skill_names, fold_caches))
        elif isinstance(child, ast.keyword):
            child_out.extend(
                _form_b_candidates(child.value, env, skill_names, fold_caches)
            )
        elif isinstance(child, ast.comprehension):
            child_out.extend(
                _form_b_candidates(child.iter, env, skill_names, fold_caches)
            )
            for if_expr in child.ifs:
                child_out.extend(
                    _form_b_candidates(if_expr, env, skill_names, fold_caches)
                )
        elif isinstance(child, ast.arguments):
            for default in child.defaults:
                child_out.extend(
                    _form_b_candidates(default, env, skill_names, fold_caches)
                )
            for kw_default in child.kw_defaults:
                if kw_default is not None:
                    child_out.extend(
                        _form_b_candidates(kw_default, env, skill_names, fold_caches)
                    )
    if _expr_might_fold_to_skill(node, env, skill_names, fold_caches):
        child_out.insert(0, node)
    return child_out


def _expr_might_fold_to_skill(
    node: ast.expr,
    env: dict[str, ast.expr],
    skill_names: set[str],
    fold_caches: _StringFoldCaches,
) -> bool:
    folded = _try_fold_string_expr(
        node,
        env,
        max_fold_len=_MAX_FOLD_LEN,
        name_cache=fold_caches.name_cache,
        node_cache=fold_caches.node_cache,
        contains_name_cache=fold_caches.contains_name_cache,
    )
    if folded is None:
        return False
    return any(_python_string_refs_skill(folded, skill) for skill in skill_names)


def _outermost_nodes(
    nodes: list[ast.expr],
    env: dict[str, ast.expr],
    skill_names: set[str],
    fold_caches: _StringFoldCaches,
) -> list[ast.expr]:
    unique = list(dict.fromkeys(nodes))
    folds_to_skill: dict[int, bool] = {}

    def _folds_to_skill_name(node: ast.expr) -> bool:
        nid = id(node)
        if nid in folds_to_skill:
            return folds_to_skill[nid]
        folded = _try_fold_string_expr(
            node,
            env,
            max_fold_len=_MAX_FOLD_LEN,
            name_cache=fold_caches.name_cache,
            node_cache=fold_caches.node_cache,
            contains_name_cache=fold_caches.contains_name_cache,
        )
        if folded is None:
            folds_to_skill[nid] = False
            return False
        result = any(_python_string_refs_skill(folded, skill) for skill in skill_names)
        folds_to_skill[nid] = result
        return result

    return [
        node
        for node in unique
        if not any(
            other is not node
            and _node_contains(other, node)
            and _folds_to_skill_name(other)
            for other in unique
        )
    ]


def _node_contains(parent: ast.AST, child: ast.AST) -> bool:
    return any(node is child for node in ast.walk(parent))


def _python_string_refs_skill(value: str, skill: str) -> bool:
    if value == skill:
        return True
    parts = value.replace("\\", "/").split("/")
    return any(
        parts[index] == "skills" and parts[index + 1] == skill
        for index in range(len(parts) - 1)
    )


def _text_refs_skill(text: str, skill: str) -> bool:
    if re.search(
        rf'(?<![A-Za-z0-9_.-])skills/{re.escape(skill)}(?![A-Za-z0-9_-])',
        text,
    ):
        return True
    return bool(re.search(rf'"{re.escape(skill)}"|\'{re.escape(skill)}\'', text))
