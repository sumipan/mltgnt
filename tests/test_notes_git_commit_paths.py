"""Path-scoped notes commits: snapshot, commit_paths, commit_written, hooks."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import mltgnt.config
from mltgnt.bridges import notes_git
from mltgnt.config import HostRoots, NotesCommitConfig, set_host_roots, set_notes_commit_config
from mltgnt.scheduler.actions.skill import run_skill
from mltgnt.scheduler.models import ScheduleJob
from mltgnt.skill.models import ProducesSpec, SideEffectsSpec, SkillMeta

PREFIX = "notes-test"
PLAIN = NotesCommitConfig(subject_prefix=PREFIX)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(mltgnt.config, "_host_roots", None)
    monkeypatch.setattr(mltgnt.config, "_notes_commit_config", None)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "no-global-config"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout


def init_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "tester")
    git(repo, "config", "user.email", "tester@example.invalid")
    git(repo, "config", "commit.gpgsign", "false")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "seed")
    return repo


@pytest.fixture
def repo(tmp_path) -> Path:
    return init_repo(tmp_path / "notes")


def head_files(repo: Path) -> list[str]:
    return git(repo, "show", "--name-only", "--format=", "HEAD").split()


def head(repo: Path) -> str:
    return git(repo, "rev-parse", "HEAD").strip()


def subject_for(n: int) -> str:
    return f"{PREFIX}: {n} files"


def commit_written(root, before, **kw):
    kw.setdefault("config", PLAIN)
    kw.setdefault("host", None)
    kw.setdefault("subject_for", subject_for)
    return notes_git.commit_written(root, before, **kw)


# --- snapshot -------------------------------------------------------------


def test_snapshot_reports_modified_untracked_and_deleted(repo):
    (repo / "keep.md").write_text("a\n", encoding="utf-8")
    (repo / "gone.md").write_text("a\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "more")
    (repo / "keep.md").write_text("b\n", encoding="utf-8")
    (repo / "gone.md").unlink()
    (repo / "sub").mkdir()
    (repo / "sub" / "new.md").write_text("n\n", encoding="utf-8")
    snap = notes_git.snapshot(repo)
    assert set(snap) == {"keep.md", "gone.md", "sub/new.md"}
    assert snap["gone.md"][1:] == (-1, -1)
    assert snap["keep.md"][2] == 2


def test_snapshot_clean_tree_is_empty(repo):
    assert notes_git.snapshot(repo) == {}


def test_snapshot_outside_repository_is_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    plain = tmp_path / "plain"
    plain.mkdir()
    assert notes_git.snapshot(plain) == {}


def test_snapshot_non_ascii_path_is_not_quoted(repo):
    name = "caf\u00e9.md"
    (repo / name).write_text("x\n", encoding="utf-8")
    assert name in notes_git.snapshot(repo)


def test_snapshot_staged_rename_reports_new_path(repo):
    git(repo, "mv", "seed.txt", "renamed.txt")
    snap = notes_git.snapshot(repo)
    assert "renamed.txt" in snap


def test_parse_porcelain_z_rename_and_copy():
    raw = b"R  new.md\0old.md\0C  copy.md\0src.md\0 M keep.md\0"
    assert notes_git._parse_porcelain_z(raw, "") == {
        "new.md": "R ",
        "old.md": "R ",
        "copy.md": "C ",
        "keep.md": " M",
    }


def test_commit_paths_index_lock_on_add_logs_error(repo, caplog):
    (repo / "a.md").write_text("a\n", encoding="utf-8")
    (repo / ".git" / "index.lock").write_text("", encoding="utf-8")
    before = head(repo)
    with caplog.at_level("DEBUG"):
        assert notes_git.commit_paths(repo, ["a.md"], "x") is None
    assert head(repo) == before
    assert any(r.levelname == "ERROR" and "index.lock" in r.getMessage() for r in caplog.records)


def test_commit_written_after_git_mv(repo):
    before = notes_git.snapshot(repo)
    git(repo, "mv", "seed.txt", "renamed.txt")
    sha = notes_git.commit_written(
        repo, before, config=PLAIN, host=None, subject_for=lambda n: f"mv {n}"
    )
    assert sha
    shown = git(repo, "show", "--name-status", "--format=", "HEAD")
    assert "renamed.txt" in shown and "seed.txt" in shown
    assert git(repo, "status", "--porcelain") == ""


def test_commit_written_after_git_rm_and_new_file(repo):
    (repo / "old.md").write_text("o\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "old")
    before = notes_git.snapshot(repo)
    git(repo, "rm", "-q", "old.md")
    (repo / "new.md").write_text("n\n", encoding="utf-8")
    sha = notes_git.commit_written(
        repo, before, config=PLAIN, host=None, subject_for=lambda n: f"rm {n}"
    )
    assert sha
    shown = git(repo, "show", "--name-status", "--format=", "HEAD")
    assert "D\told.md" in shown and "A\tnew.md" in shown
    assert git(repo, "status", "--porcelain") == ""


# --- commit_paths ---------------------------------------------------------


def test_commit_paths_commits_only_given_paths(repo):
    (repo / "a.md").write_text("a\n", encoding="utf-8")
    (repo / "b.md").write_text("b\n", encoding="utf-8")
    sha = notes_git.commit_paths(repo, ["a.md"], "only a")
    assert sha == git(repo, "rev-parse", "--short", "HEAD").strip()
    assert head_files(repo) == ["a.md"]
    assert git(repo, "status", "--porcelain").split() == ["??", "b.md"]
    assert git(repo, "log", "--format=%s", "-1").strip() == "only a"


def test_commit_paths_without_paths_or_changes_returns_none(repo):
    before = head(repo)
    assert notes_git.commit_paths(repo, [], "x") is None
    assert notes_git.commit_paths(repo, ["seed.txt"], "x") is None
    assert head(repo) == before


def install_failing_commit_hook(repo: Path, message: str) -> None:
    hook = repo / ".git" / "hooks" / "pre-commit"
    hook.write_text(f"#!/bin/sh\necho '{message}' >&2\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)


def test_commit_paths_returns_none_when_commit_fails(repo):
    install_failing_commit_hook(repo, "rejected")
    (repo / "a.md").write_text("a\n", encoding="utf-8")
    before = head(repo)
    assert notes_git.commit_paths(repo, ["a.md"], "x") is None
    assert head(repo) == before


def test_commit_paths_returns_none_when_git_is_unavailable(repo, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty-bin"))
    assert notes_git.commit_paths(repo, ["a.md"], "x") is None


def test_commit_paths_retries_on_index_lock_then_gives_up(repo):
    install_failing_commit_hook(repo, "fatal: index.lock exists")
    (repo / "a.md").write_text("a\n", encoding="utf-8")
    before = head(repo)
    assert notes_git.commit_paths(repo, ["a.md"], "x") is None
    assert head(repo) == before


# --- commit_written -------------------------------------------------------


def test_commit_written_skips_paths_unchanged_since_before(repo):
    (repo / "old.md").write_text("old\n", encoding="utf-8")
    before = notes_git.snapshot(repo)
    (repo / "new.md").write_text("new\n", encoding="utf-8")
    assert commit_written(repo, before)
    assert head_files(repo) == ["new.md"]
    assert git(repo, "status", "--porcelain").split() == ["??", "old.md"]


def test_commit_written_honors_allow_subject_and_body(repo):
    before = notes_git.snapshot(repo)
    (repo / "yes.md").write_text("1\n", encoding="utf-8")
    (repo / "no.txt").write_text("2\n", encoding="utf-8")
    sha = commit_written(repo, before, allow=lambda p: p.endswith(".md"))
    assert sha
    assert head_files(repo) == ["yes.md"]
    assert git(repo, "log", "--format=%s", "-1").strip() == subject_for(1)
    assert git(repo, "log", "--format=%b", "-1").strip() == "yes.md"
    assert git(repo, "status", "--porcelain").split() == ["??", "no.txt"]


def test_commit_written_nothing_qualifies_returns_none(repo):
    before = notes_git.snapshot(repo)
    assert commit_written(repo, before) is None
    (repo / "x.txt").write_text("x\n", encoding="utf-8")
    assert commit_written(repo, before, allow=lambda p: False) is None
    assert git(repo, "log", "--format=%s", "-1").strip() == "seed"


def test_commit_written_allow_raising_returns_none(repo):
    before = notes_git.snapshot(repo)
    (repo / "x.md").write_text("x\n", encoding="utf-8")

    def boom(_p: str) -> bool:
        raise RuntimeError("bad filter")

    assert commit_written(repo, before, allow=boom) is None
    assert git(repo, "log", "--format=%s", "-1").strip() == "seed"


# --- pre-commit hooks -----------------------------------------------------

RECORD = (
    "import json,os,sys;"
    "open(sys.argv[1],'w').write(json.dumps("
    "{'argv':sys.argv[2:],'notes':os.environ.get('MLTGNT_NOTES_DIR'),'cwd':os.getcwd()}))"
)


def hook_cfg(*argv: str) -> NotesCommitConfig:
    return NotesCommitConfig(subject_prefix=PREFIX, pre_commit=(tuple(argv),))


def changed_one(repo: Path) -> dict:
    before = notes_git.snapshot(repo)
    (repo / "a.md").write_text("a\n", encoding="utf-8")
    return before


def test_pre_commit_receives_paths_and_notes_dir(repo, tmp_path):
    marker = tmp_path / "marker.json"
    before = changed_one(repo)
    cfg = hook_cfg(sys.executable, "-c", RECORD, str(marker))
    assert commit_written(repo, before, config=cfg)
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["argv"] == ["a.md"]
    assert Path(data["notes"]) == repo
    assert head_files(repo) == ["a.md"]


def test_run_pre_commit_without_host_uses_notes_root_as_cwd(repo, tmp_path):
    marker = tmp_path / "cwd.json"
    notes_git.run_pre_commit(repo, None, [(sys.executable, "-c", RECORD, str(marker))], ["p"])
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert Path(data["cwd"]).resolve() == repo.resolve()
    assert data["argv"] == ["p"]


@pytest.mark.parametrize(
    "argv",
    [
        (sys.executable, "-c", "import sys; sys.exit(3)"),
        ("definitely-not-an-executable-xyz",),
        (sys.executable, "-c", "print('x' * 5000); import sys; print('y' * 5000, file=sys.stderr)"),
    ],
    ids=["nonzero", "missing", "verbose"],
)
def test_commit_happens_when_hook_fails(repo, argv):
    before = changed_one(repo)
    assert commit_written(repo, before, config=hook_cfg(*argv))
    assert head_files(repo) == ["a.md"]


def test_commit_happens_when_hook_times_out(repo, monkeypatch):
    real_run = subprocess.run

    def fake_run(cmd, *a, **kw):
        if cmd[0] == sys.executable:
            raise subprocess.TimeoutExpired(cmd, 60, output=b"o" * 3000)
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", fake_run)
    before = changed_one(repo)
    assert commit_written(repo, before, config=hook_cfg(sys.executable, "-c", "pass"))
    assert head_files(repo) == ["a.md"]


def test_hook_reverting_file_drops_path(repo):
    (repo / "seed.txt").write_text("changed\n", encoding="utf-8")
    before = {}
    code = "import sys; open(sys.argv[1], 'w').write('seed\\n')"
    cfg = hook_cfg(sys.executable, "-c", code)
    start = head(repo)
    assert commit_written(repo, before, config=cfg) is None
    assert head(repo) == start


# --- notes tree inside a repository subdirectory --------------------------


@pytest.fixture
def sub_root(tmp_path) -> Path:
    top = init_repo(tmp_path / "repo")
    root = top / "notes"
    (root / "daily").mkdir(parents=True)
    (root / "daily" / "seed.md").write_text("s\n", encoding="utf-8")
    git(top, "add", "-A")
    git(top, "commit", "-q", "-m", "notes seed")
    return root


def test_subdirectory_root_snapshot_is_relative(sub_root):
    (sub_root / "daily" / "a.md").write_text("a\n", encoding="utf-8")
    (sub_root.parent / "outside.md").write_text("o\n", encoding="utf-8")
    assert set(notes_git.snapshot(sub_root)) == {"daily/a.md"}


def test_subdirectory_root_commit_written(sub_root):
    before = notes_git.snapshot(sub_root)
    (sub_root / "daily" / "a.md").write_text("a\n", encoding="utf-8")
    (sub_root.parent / "outside.md").write_text("o\n", encoding="utf-8")
    assert commit_written(sub_root, before)
    assert head_files(sub_root.parent) == ["notes/daily/a.md"]


# --- scheduled skill ------------------------------------------------------


def test_scheduled_skill_commits_only_declared_write(tmp_path, monkeypatch):
    notes = init_repo(tmp_path / "notes-root")
    host = tmp_path / "host"
    host.mkdir()
    set_host_roots(HostRoots(notes=notes, host=host))
    set_notes_commit_config(PLAIN)

    skill_dir = tmp_path / "skills" / "demo"
    skill_dir.mkdir(parents=True)
    path = skill_dir / "SKILL.md"
    path.write_text(
        "---\nname: demo\ndescription: demo\nskill_io: v1\n"
        "produces:\n  status_markers: [DONE]\n---\nDo the thing.\n",
        encoding="utf-8",
    )
    meta = SkillMeta(
        name="demo",
        description="demo",
        argument_hint="",
        model=None,
        path=path,
        skill_io="v1",
        produces=ProducesSpec(status_markers=["DONE"]),
        side_effects=SideEffectsSpec(writes=["${" + "NOTES_ROOT" + "}/daily/*.md"]),
    )

    line = json.dumps({"uuid": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", "engine": "claude"})
    monkeypatch.setattr("ghdag.pipeline.TaskQueue.enqueue", lambda self, *a, **k: [line])

    def _wait(*_a, **_k):
        (notes / "daily").mkdir(exist_ok=True)
        (notes / "daily" / "today.md").write_text("t\n", encoding="utf-8")
        (notes / "stray.txt").write_text("s\n", encoding="utf-8")
        return SimpleNamespace(
            outcome="success",
            final_body="report\nPIPELINE_STATUS: DONE",
            reply=None,
            output_tail="",
            done="",
            stderr_path=None,
            resumed=False,
        )

    monkeypatch.setattr("ghdag.pipeline.wait_result", _wait)
    persona_dir = tmp_path / "personas"
    persona_dir.mkdir()
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    job = ScheduleJob(
        id="j1",
        mode="interval",
        action="skill",
        notify="none",
        timezone="UTC",
        timeout_seconds=5,
        action_args={"skill": "demo", "engine": "claude"},
    )
    run_skill(
        job,
        persona_dir=persona_dir,
        skill_registry={"demo": meta},
        default_tz="UTC",
        repo_root=repo_root,
    )
    assert head_files(notes) == ["daily/today.md"]
    assert git(notes, "status", "--porcelain").split() == ["??", "stray.txt"]
