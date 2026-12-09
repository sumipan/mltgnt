"""tests/test_files_adapter.py

Unit tests for mltgnt.bridges.files_adapter.
Verify md_read / md_write read and write real files via ghdag.files.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from mltgnt.bridges.files_adapter import md_read, md_write


class TestMdRead:
    def test_delegates_to_ghdag_files_md_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "some" / "path.md").parent.mkdir(parents=True)
        (tmp_path / "some" / "path.md").write_text("file body", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        result = md_read("some/path.md")
        assert result.content == "file body"

    def test_repo_root_propagates(self, tmp_path: Path) -> None:
        (tmp_path / "file.md").write_text("data", encoding="utf-8")
        result = md_read("file.md", repo_root=tmp_path)
        assert result.content == "data"

    def test_return_value_is_passed_through(self):
        with patch("ghdag.files.md_read", return_value={"key": "value"}):
            result = md_read("path.md")
        assert result == {"key": "value"}


class TestMdWrite:
    def test_delegates_to_ghdag_files_md_write(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        md_write("out.md", "hello")
        assert (tmp_path / "out.md").read_text(encoding="utf-8") == "hello"

    def test_repo_root_propagates(self, tmp_path: Path) -> None:
        md_write("out.md", "body", repo_root=tmp_path)
        assert (tmp_path / "out.md").read_text(encoding="utf-8") == "body"

    def test_return_value_is_passed_through(self):
        with patch("ghdag.files.md_write", return_value=42):
            result = md_write("out.md", "x")
        assert result == 42
