"""Shared pytest fixtures."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mltgnt.config.language import LanguagePack
from mltgnt.memory._commit import flush_memory_commits

_VCS_ENV = ("ENABLE_GIT", "GHDAG_VCS_CONFIG", "GHDAG_AUDIT_PATH")


@pytest.fixture(scope="session")
def memory_commit_isolation_cwd(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Empty directory used as cwd when draining pending memory commits after each test."""
    return tmp_path_factory.mktemp("memory_commit_isolation")


@pytest.fixture(autouse=True)
def _isolate_memory_commits(
    monkeypatch: pytest.MonkeyPatch,
    memory_commit_isolation_cwd: Path,
):
    """Keep memory commits off real repos: clear VCS env, drain pending commits via NullSink."""
    for name in _VCS_ENV:
        monkeypatch.delenv(name, raising=False)
    yield
    for name in _VCS_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(memory_commit_isolation_cwd)
    flush_memory_commits()


@pytest.fixture(scope="session")
def ascii_pack() -> LanguagePack:
    """ASCII LanguagePack for verifying detection logic without CJK text."""
    return LanguagePack(
        work_request_markers=("please", "update", "revise", "polish", "fix", "create", "make"),
        create_request_markers=("create", "make", "new-file"),
        deferred_patterns=(
            re.compile(r"will do later"),
            re.compile(r"hold on"),
            re.compile(r"working on it"),
            re.compile(r"later"),
        ),
        compress_prompt_template=(
            "Generate a v2.1 light block from the heavy block below.\n\n"
            "Required sections: **tone**, **values**, **positive-reaction**, **friction**\n\n"
            "Heavy block:\n{heavy_text}"
        ),
        v21_required_sections=("**tone**", "**values**", "**positive-reaction**", "**friction**"),
        v21_example_section="**speech-example**",
        meta_header_needles=(
            "as-persona (stdout-equivalent)",
            "as-persona",
        ),
        dedupe_opener_re=re.compile(r"^this-week \([^)]{1,80}\) plan[,]", re.MULTILINE),
        persona_cut_re=re.compile(r"\n\npersona-\w+ tone-body starts"),
        exclude_stems=frozenset({"sample-persona"}),
    )
