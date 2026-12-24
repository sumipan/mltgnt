from __future__ import annotations

from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS_DIR = _REPO_ROOT / ".github" / "workflows"


def _workflow_files() -> list[Path]:
    if not _WORKFLOWS_DIR.is_dir():
        return []
    files: list[Path] = []
    for pattern in ("*.yml", "*.yaml"):
        files.extend(_WORKFLOWS_DIR.glob(pattern))
    return sorted(files)


_WORKFLOW_PATHS = _workflow_files()


def test_workflow_files_exist() -> None:
    assert _WORKFLOW_PATHS, "expected at least one workflow file under .github/workflows/"


@pytest.mark.parametrize("workflow_path", _WORKFLOW_PATHS, ids=lambda p: p.name)
def test_workflow_has_read_only_top_level_permissions(workflow_path: Path) -> None:
    data = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    permissions = data.get("permissions")
    assert isinstance(permissions, dict), "missing top-level permissions mapping"
    assert permissions.get("contents") == "read"
    for value in permissions.values():
        assert value != "write", "top-level permissions must not include write"