from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CI_PATH = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
_PYPROJECT = _REPO_ROOT / "pyproject.toml"


def _jobs() -> dict:
    return yaml.safe_load(_CI_PATH.read_text(encoding="utf-8"))["jobs"]


def _job() -> dict:
    return _jobs()["lowest-deps"]


def _runs(job: dict) -> list[str]:
    return [s["run"] for s in job["steps"] if isinstance(s.get("run"), str)]


def test_pyproject_lower_bounds() -> None:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    assert "numpy>=2.3.2" in deps
    assert "scikit-learn>=1.7.2" in deps


def test_job_exists_without_if() -> None:
    assert "lowest-deps" in _jobs()
    assert "if" not in _job()


def test_job_reads_floors_from_pyproject() -> None:
    assert any(
        "pyproject.toml" in r and "numpy" in r and "scikit-learn" in r for r in _runs(_job())
    )


def test_job_does_not_hardcode_floors() -> None:
    job = _job()
    values = _runs(job)
    for step in job["steps"]:
        values.extend(str(v) for v in (step.get("env") or {}).values())
    for value in values:
        assert "2.3.2" not in value
        assert "1.7.2" not in value


def test_version_check_precedes_pytest() -> None:
    steps = _job()["steps"]
    runs = [s.get("run", "") if isinstance(s.get("run"), str) else "" for s in steps]
    check = [i for i, r in enumerate(runs) if "importlib.metadata" in r]
    tests = [i for i, r in enumerate(runs) if "pytest" in r]
    assert check and tests
    assert min(check) < min(tests)


def test_ok_job_requires_lowest_deps() -> None:
    ok = _jobs()["ok"]
    assert "lowest-deps" in ok["needs"]
    assert any("needs['lowest-deps'].result == 'success'" in r for r in _runs(ok))
