from __future__ import annotations

from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CI_PATH = _REPO_ROOT / ".github" / "workflows" / "ci.yml"
_CHECKS_PATH = _REPO_ROOT / ".issuesmith" / "checks.yaml"

_CHECK_TOKENS = ("ruff", "mypy", "lint-imports", "scripts/lint-boundary.sh")


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _quality_check_commands(ci_path: Path) -> list[str]:
    data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    steps = data["jobs"]["quality"]["steps"]
    commands: list[str] = []
    for step in steps:
        run = step.get("run")
        if isinstance(run, str) and any(token in run for token in _CHECK_TOKENS):
            commands.append(run)
    return commands


def _lint_command(checks_path: Path) -> str:
    data = yaml.safe_load(checks_path.read_text(encoding="utf-8"))
    command = data["lint"]["command"]
    if isinstance(command, list):
        return " ".join(str(part) for part in command)
    return str(command)


def _missing(ci_path: Path, checks_path: Path) -> list[str]:
    lint = _normalize(_lint_command(checks_path))
    return [
        _normalize(cmd)
        for cmd in _quality_check_commands(ci_path)
        if _normalize(cmd) not in lint
    ]


def test_quality_job_has_check_commands() -> None:
    commands = _quality_check_commands(_CI_PATH)
    for token in _CHECK_TOKENS:
        assert any(token in cmd for cmd in commands), f"no CI quality command for {token}"


def test_lint_command_covers_quality_checks() -> None:
    missing = _missing(_CI_PATH, _CHECKS_PATH)
    assert missing == [], f"lint command lacks CI quality checks: {missing}"


def test_missing_check_is_detected(tmp_path: Path) -> None:
    ci_copy = tmp_path / "ci.yml"
    ci_copy.write_text(_CI_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    checks = tmp_path / "checks.yaml"
    checks.write_text(
        yaml.safe_dump(
            {
                "lint": {
                    "command": [
                        "sh",
                        "-c",
                        "ruff check src/ && mypy src/mltgnt/ "
                        "&& bash scripts/lint-boundary.sh",
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    assert _missing(ci_copy, checks) == ["lint-imports"]
