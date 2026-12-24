"""$REPO_ROOT substitution in skill bodies comes from HostRoots.host."""
from __future__ import annotations

import pytest

import mltgnt.config
from mltgnt.config import HostRoots, set_host_roots
from mltgnt.exceptions import ConfigError
from mltgnt.skill.runner import _substitute


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.delenv("REPO_ROOT", raising=False)


def _set_roots(tmp_path):
    notes = tmp_path / "notes"
    host = tmp_path / "host"
    notes.mkdir()
    host.mkdir()
    set_host_roots(HostRoots(notes=notes, host=host))
    return host


def test_host_root_substituted(tmp_path):
    host = _set_roots(tmp_path)
    assert _substitute("cd $REPO_ROOT && ls", "", "", "/s") == f"cd {host} && ls"


def test_env_ignored_when_host_roots_set(tmp_path, monkeypatch):
    host = _set_roots(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setenv("REPO_ROOT", str(other))
    out = _substitute("cd $REPO_ROOT", "", "", "/s")
    assert str(host) in out
    assert str(other) not in out


def test_env_set_without_host_roots_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    with pytest.raises(ConfigError) as ei:
        _substitute("cd $REPO_ROOT", "", "", "/s")
    err = ei.value
    assert err.code == "ENV_REMOVED"
    assert "REPO_ROOT" in str(err)
    assert "set_host_roots" in err.hint


def test_env_set_without_placeholder_ok(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    assert _substitute("echo $PERSONA", "", "p", "/s") == "echo p"


def test_similar_token_does_not_raise(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    assert _substitute("echo $REPO_ROOTX", "", "", "/s") == "echo $REPO_ROOTX"


def test_blank_env_does_not_raise(monkeypatch):
    monkeypatch.setenv("REPO_ROOT", "  ")
    assert _substitute("cd $REPO_ROOT", "", "", "/s") == "cd "


def test_unset_everything_renders_empty():
    assert _substitute("cd $REPO_ROOT", "", "", "/s") == "cd "


def test_passthrough_does_not_override_builtin(tmp_path, monkeypatch):
    host = _set_roots(tmp_path)
    monkeypatch.setenv("REPO_ROOT", str(tmp_path / "other"))
    out = _substitute("$REPO_ROOT", "", "", "/s", passthrough_env=("REPO_ROOT",))
    assert out == str(host)
