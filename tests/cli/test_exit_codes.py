"""CLI exit code 0/1/2/3 checks (Issue #1254)."""
import os
from unittest.mock import MagicMock, patch

import pytest

from mltgnt.cli.main import main
from mltgnt.exceptions import ConfigError, DependencyError


def test_invalid_components_format_exits_2(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--components", "invalid"])
    assert exc_info.value.code == 2
    assert "error[CONFIG_INVALID]:" in capsys.readouterr().err


def test_missing_components_module_reports_code_and_hint(capsys):
    """AC-4 — config errors print machine-readable stderr and exit 2."""
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--components", "nope.mod:fn"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "error[CONFIG_INVALID]:" in err
    assert "hint: Use MODULE:FUNCTION, for example host.components:build." in err


def test_empty_module_name_exits_2(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--components", ":func"])
    assert exc_info.value.code == 2


def test_empty_function_name_exits_2(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--components", "os:"])
    assert exc_info.value.code == 2


def test_module_not_found_exits_2(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--components", "nonexistent.module:fn"])
    assert exc_info.value.code == 2


def test_valid_os_getcwd_resolves(capsys, tmp_path):
    """Resolvable ``--components`` builds a DaemonRunner and runs it (CLI side effects)."""
    mock_runner = MagicMock()

    with patch("mltgnt.cli.run.DaemonRunner", return_value=mock_runner) as mock_runner_cls:
        pid_file = str(tmp_path / "test.pid")
        main(["run", "--components", "os:getcwd", "--pid-file", pid_file])

        mock_runner_cls.assert_called_once()
        call_kwargs = mock_runner_cls.call_args.kwargs
        assert call_kwargs["components"] == os.getcwd()
        mock_runner.run.assert_called_once()


def test_pid_lock_failure_exits_3(capsys, tmp_path, monkeypatch):
    mod_path = tmp_path / "empty_components.py"
    mod_path.write_text(
        "def build():\n"
        "    return []\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    pid_file = tmp_path / "daemon.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        main([
            "run",
            "--components", "empty_components:build",
            "--pid-file", str(pid_file),
        ])
    assert exc_info.value.code == 3
    err = capsys.readouterr().err
    assert "error[DEPENDENCY_FAILED]:" in err


def test_mltgnt_error_exits_1(capsys, tmp_path, monkeypatch):
    """AC-6 — generic MltgntError prints code, hint, and exits 1."""
    from mltgnt.exceptions import MltgntError

    mod_path = tmp_path / "raises_mltgnt.py"
    mod_path.write_text(
        "from mltgnt.exceptions import MltgntError\n"
        "def build():\n"
        '    raise MltgntError("generic", hint="retry with valid input")\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--components", "raises_mltgnt:build"])
    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "error[MLTGNT_ERROR]: generic" in err
    assert "hint: retry with valid input" in err


def test_config_error_from_execute_exits_2(capsys):
    with patch("mltgnt.cli.run.execute", side_effect=ConfigError("bad config")):
        with pytest.raises(SystemExit) as exc_info:
            main(["run", "--components", "m:m"])
        assert exc_info.value.code == 2


def test_dependency_error_from_execute_exits_3(capsys):
    with patch("mltgnt.cli.run.execute", side_effect=DependencyError("dep failed")):
        with pytest.raises(SystemExit) as exc_info:
            main(["run", "--components", "m:m"])
        assert exc_info.value.code == 3
