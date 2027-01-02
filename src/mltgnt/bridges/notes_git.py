"""Git snapshot and path-scoped commits for the notes tree (internal)."""
from __future__ import annotations

import logging
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from mltgnt.config import NotesCommitConfig
from mltgnt.env import env_snapshot

__all__: list[str] = []

_log = logging.getLogger(__name__)

_FILE_STATE = tuple[str, int, int]


def snapshot(root: Path) -> dict[str, _FILE_STATE]:
    """Return dirty paths under ``root`` with status and file metadata."""
    try:
        prefix = _git_output(root, ["rev-parse", "--show-prefix"]).strip()
    except (subprocess.CalledProcessError, OSError) as exc:
        _log.warning("[notes_git] snapshot skipped: %s", exc)
        return {}

    try:
        raw = subprocess.check_output(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "core.quotepath=off",
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
                "--",
                ".",
            ],
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        _log.warning("[notes_git] snapshot skipped: %s", exc)
        return {}

    paths = _parse_porcelain_z(raw, prefix)
    result: dict[str, _FILE_STATE] = {}
    for rel, xy in paths.items():
        full = root / rel
        if full.is_file():
            st = full.stat()
            result[rel] = (xy, st.st_mtime_ns, st.st_size)
        else:
            result[rel] = (xy, -1, -1)
    return result


def changed_between(
    before: dict[str, _FILE_STATE],
    after: dict[str, _FILE_STATE],
) -> list[str]:
    """Paths newly dirty or changed between two snapshots (sorted)."""
    changed: list[str] = []
    for path, state in after.items():
        if path not in before or before[path] != state:
            changed.append(path)
    changed.sort()
    return changed


def commit_paths(
    root: Path,
    paths: Sequence[str],
    subject: str,
    body: str = "",
) -> str | None:
    """Stage and commit only ``paths``; return short HEAD sha or ``None``."""
    if not paths:
        return None
    path_args = list(paths)
    for attempt in range(3):
        adding = False
        try:
            add_args = _addable_paths(root, path_args)
            if add_args:
                adding = True
                _git_run(root, ["add", "-A", "--", *add_args], check=True)
                adding = False
            if _git_run(root, ["diff", "--cached", "--quiet", "--", *path_args]).returncode == 0:
                return None
            commit_argv = ["commit", "--only", "-m", subject]
            if body:
                commit_argv.extend(["-m", body])
            commit_argv.extend(["--", *path_args])
            _git_run(root, commit_argv, check=True)
            return _git_output(root, ["rev-parse", "--short", "HEAD"]).strip()
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or b"").decode(errors="replace")
            if "index.lock" in stderr and attempt < 2:
                _log.debug("[notes_git] index.lock present, retrying: %s", stderr.strip())
                time.sleep(1)
                continue
            if adding:
                _log.error("[notes_git] git add failed; notes not committed: %s", stderr or exc)
                return None
            _log.warning("[notes_git] commit_paths failed: %s", stderr or exc)
            return None
        except OSError as exc:
            _log.warning("[notes_git] commit_paths failed: %s", exc)
            return None
    return None


def _addable_paths(root: Path, paths: Sequence[str]) -> list[str]:
    """Paths git can match as a pathspec: present on disk or in the index."""
    on_disk = [p for p in paths if (root / p).exists() or (root / p).is_symlink()]
    rest = [p for p in paths if p not in on_disk]
    if not rest:
        return on_disk
    try:
        listed = _git_run(root, ["ls-files", "-z", "--", *rest]).stdout
    except OSError:
        return on_disk
    indexed = {
        part.decode("utf-8", errors="surrogateescape") for part in listed.split(b"\0") if part
    }
    return [p for p in paths if p in on_disk or p in indexed]


def run_pre_commit(
    root: Path,
    host: Path | None,
    commands: Sequence[Sequence[str]],
    paths: Sequence[str],
) -> None:
    """Run configured pre-commit hooks; outcome does not gate commit.

    Hooks receive the notes tree root via ``MLTGNT_NOTES_DIR``.
    """
    cwd = host if host is not None else root
    env = {**env_snapshot(), "MLTGNT_NOTES_DIR": str(root)}
    path_args = list(paths)
    for argv in commands:
        cmd = [*argv, *path_args]
        try:
            completed = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                capture_output=True,
                timeout=60,
                check=False,
            )
            _log_pre_commit_output(completed.stdout, completed.stderr, completed.returncode)
        except subprocess.TimeoutExpired as exc:
            _log.warning(
                "[notes_git] pre_commit timed out argv=%r stdout_tail=%s stderr_tail=%s",
                argv,
                _tail_text(exc.stdout),
                _tail_text(exc.stderr),
            )
        except OSError as exc:
            _log.warning("[notes_git] pre_commit failed argv=%r: %s", argv, exc)


def commit_written(
    root: Path,
    before: dict[str, _FILE_STATE],
    *,
    config: NotesCommitConfig,
    host: Path | None,
    subject_for: Callable[[int], str],
    allow: Callable[[str], bool] | None = None,
) -> str | None:
    """Commit paths that changed since ``before``, honoring filters and hooks."""
    try:
        after = snapshot(root)
        paths = [
            p
            for p in changed_between(before, after)
            if allow is None or allow(p)
        ]
        if not paths:
            return None
        if config.pre_commit:
            run_pre_commit(root, host, config.pre_commit, paths)
            after_hook = snapshot(root)
            paths = [
                p
                for p in paths
                if p in after_hook and after_hook[p] != before.get(p)
            ]
            if not paths:
                return None
        return commit_paths(
            root,
            paths,
            subject_for(len(paths)),
            body="\n".join(paths),
        )
    except Exception as exc:
        _log.warning("[notes_git] commit_written failed: %s", exc)
        return None


def _parse_porcelain_z(raw: bytes, prefix: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    parts = raw.split(b"\0")
    idx = 0
    while idx < len(parts):
        chunk = parts[idx]
        idx += 1
        if not chunk or len(chunk) < 4 or chunk[2:3] != b" ":
            continue
        xy = chunk[0:2].decode("ascii", errors="replace")
        path = chunk[3:].decode("utf-8", errors="surrogateescape")
        rel = _strip_repo_prefix(path, prefix)
        if rel:
            entries[rel] = xy
        if xy[0] in ("R", "C") and idx < len(parts) and parts[idx]:
            old = parts[idx].decode("utf-8", errors="surrogateescape")
            idx += 1
            if xy[0] == "R":
                old_rel = _strip_repo_prefix(old, prefix)
                if old_rel:
                    entries[old_rel] = xy
    return entries


def _strip_repo_prefix(path: str, prefix: str) -> str:
    posix = path.replace("\\", "/")
    if not prefix:
        return posix
    norm = prefix if prefix.endswith("/") else f"{prefix}/"
    if posix == prefix.rstrip("/"):
        return posix.split("/")[-1] if "/" in posix else posix
    if posix.startswith(norm):
        return posix[len(norm) :]
    if posix == prefix:
        return "."
    return posix


def _git_output(root: Path, args: list[str]) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args],
        stderr=subprocess.PIPE,
    ).decode()


def _git_run(
    root: Path,
    args: list[str],
    *,
    check: bool = False,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        check=check,
    )


def _tail_text(data: bytes | str | None, *, limit: int = 2000) -> str:
    if data is None:
        return ""
    text = data.decode(errors="replace") if isinstance(data, bytes) else data
    if len(text) <= limit:
        return text
    return text[-limit:]


def _log_pre_commit_output(stdout: bytes, stderr: bytes, returncode: int) -> None:
    _log.info(
        "[notes_git] pre_commit exit=%s stdout_tail=%s stderr_tail=%s",
        returncode,
        _tail_text(stdout),
        _tail_text(stderr),
    )
