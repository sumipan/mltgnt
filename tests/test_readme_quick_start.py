"""The README Quick Start runs as written."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _quick_start_steps(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    assert "## Quick Start" in lines, "README.md has no '## Quick Start' heading"
    start = lines.index("## Quick Start") + 1
    steps: list[tuple[str, str]] = []
    info: str | None = None
    block: list[str] = []
    for line in lines[start:]:
        if info is None:
            if line.startswith("## "):
                break
            m = re.match(r"^```(\S*)\s*$", line)
            if m:
                info, block = m.group(1), []
            continue
        if line.startswith("```"):
            if info == "python":
                steps.append(("python", "\n".join(block)))
            else:
                steps.extend(
                    ("command", b.strip()) for b in block if b.strip().startswith("mltgnt ")
                )
            info = None
            continue
        block.append(line)
    return steps


def test_quick_start_commands_exit_zero(tmp_path: Path) -> None:
    steps = _quick_start_steps((ROOT / "README.md").read_text(encoding="utf-8"))
    assert any(k == "python" for k, _ in steps)
    assert any(k == "command" for k, _ in steps)

    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([os.path.dirname(sys.executable), env.get("PATH", "")])
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    for kind, body in steps:
        if kind == "python":
            argv = [sys.executable, "-c", body]
        else:
            argv = [sys.executable, "-m", "mltgnt", *shlex.split(body)[1:]]
        r = subprocess.run(
            argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
        )
        assert r.returncode == 0, f"step failed: {body}\n{r.stderr}"
