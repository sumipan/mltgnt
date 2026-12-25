"""src/mltgnt reads the process environment through mltgnt.env, except for the listed sites."""
import ast
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "mltgnt"

OWNER = "env.py"

ALLOWED: dict[str, str] = {
    "media/slack/app.py": "media config loading, moved in a later request",
    "media/matrix/client.py": "media config loading, moved in a later request",
    "media/hub/client.py": "media config loading, moved in a later request",
    "media/hub/server.py": "media config loading, moved in a later request",
}

_NAMES = {"environ", "getenv"}


def env_read_hits(source: str) -> list[int]:
    hits: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
            and node.attr in _NAMES
        ):
            hits.append(node.lineno)
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "os"
            and any(a.name in _NAMES for a in node.names)
        ):
            hits.append(node.lineno)
    return sorted(hits)


def scan(root: Path) -> list[str]:
    out: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel == OWNER or rel in ALLOWED:
            continue
        out.extend(f"{rel}:{n}" for n in env_read_hits(path.read_text(encoding="utf-8")))
    return out


def stale_allow_rows(root: Path) -> list[str]:
    stale: list[str] = []
    for rel in ALLOWED:
        path = root / rel
        if not path.is_file() or not env_read_hits(path.read_text(encoding="utf-8")):
            stale.append(rel)
    return stale


def test_env_reads_only_in_owner_and_allow_list():
    assert scan(SRC) == []


def test_allow_list_rows_match_real_reads():
    assert stale_allow_rows(SRC) == []
    assert env_read_hits((SRC / OWNER).read_text(encoding="utf-8"))


def test_scan_reports_extra_read(tmp_path):
    copy = tmp_path / "mltgnt"
    shutil.copytree(SRC, copy)
    target = copy / "skill" / "runner.py"
    with target.open("a", encoding="utf-8") as f:
        f.write('\nimport os\nX = os.environ.get("X")\n')
    hits = scan(copy)
    assert len(hits) == 1
    assert hits[0].startswith("skill/runner.py:")


def test_allow_list_row_without_read_fails(tmp_path):
    for rel in ALLOWED:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("X = 1\n", encoding="utf-8")
    assert sorted(stale_allow_rows(tmp_path)) == sorted(ALLOWED)
