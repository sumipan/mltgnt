import os

from mltgnt.env import env_is_set, env_snapshot, live_environ, read_env


def test_read_env_value_and_default(monkeypatch):
    monkeypatch.setenv("MLTGNT_T_VAR", "v")
    assert read_env("MLTGNT_T_VAR") == "v"
    monkeypatch.delenv("MLTGNT_T_VAR")
    assert read_env("MLTGNT_T_VAR") == ""
    assert read_env("MLTGNT_T_VAR", "d") == "d"


def test_env_is_set_empty_value(monkeypatch):
    monkeypatch.setenv("MLTGNT_T_VAR", "")
    assert env_is_set("MLTGNT_T_VAR") is True
    monkeypatch.delenv("MLTGNT_T_VAR")
    assert env_is_set("MLTGNT_T_VAR") is False


def test_env_snapshot_is_copy(monkeypatch):
    monkeypatch.delenv("MLTGNT_T_VAR", raising=False)
    snap = env_snapshot()
    snap["MLTGNT_T_NEW"] = "x"
    assert "MLTGNT_T_NEW" not in os.environ
    monkeypatch.setenv("MLTGNT_T_VAR", "1")
    assert "MLTGNT_T_VAR" not in snap
    assert env_snapshot()["MLTGNT_T_VAR"] == "1"


def test_live_environ_is_live(monkeypatch):
    env = live_environ()
    assert env is os.environ
    monkeypatch.setenv("MLTGNT_T_LIVE", "1")
    assert env["MLTGNT_T_LIVE"] == "1"
