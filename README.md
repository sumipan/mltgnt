# mltgnt

## Title / Positioning

**Building blocks for persona agents that live in chat: who they are (persona), what they remember (memory), what they can do (skills), when they act (scheduler and loop), and where they talk (media).**

Documentation in this file tracks `origin/main` at implementation time and is aligned with `src/mltgnt/` exports, CLI argparse, config dataclasses, and exception types.

mltgnt is a Python library. It sits between an execution engine and the application that hosts your agents:

| Layer | Owner | Responsibility |
|-------|-------|----------------|
| Engine | [ghdag](https://github.com/sumipan/ghdag) | DAG execution, LLM engines, VCS sinks |
| Library | **mltgnt** | Domain types and behavior: personas, memory, skills, agent loop, routing, scheduler, conversation state, media (the `MediaClient` contract and the Slack / WebChat / hub / Matrix implementations) |
| Host | Your application | Processes, credentials, filesystem paths, deployment |

All LLM calls and git commits go out through `mltgnt.bridges`, which is the only package that imports ghdag. mltgnt ships Slack, WebChat, hub, and Matrix media; your own medium plugs in through the same Protocol, `MediaClient`.

## Status

![Status](https://img.shields.io/badge/status-Pre--1.0-orange)
[![version](https://img.shields.io/github/v/tag/sumipan/mltgnt?sort=semver&label=version)](https://github.com/sumipan/mltgnt/releases)

Pre-1.0. A minor release may change the API. See [Public API Stability](#public-api-stability).

## Not

Scope boundaries for the library (not an LLM client, DAG engine, host, or chat bot vendor):

| mltgnt is not | Use instead |
|---------------|-------------|
| An LLM SDK | mltgnt ships no model client. `call_llm` and `run_job` in `mltgnt.bridges.ghdag_bridge` hand the work to ghdag. |
| A DAG engine | Queueing, dependency resolution, cancellation, and job state belong to ghdag. mltgnt builds the steps and waits for the results. |
| A host runtime | The host supplies paths, secrets, and the process layout. `mltgnt run` only starts the components that a host factory returns. |
| A Slack bot | Slack, WebChat, hub, and Matrix live in this library. Optional extras (`mltgnt[slack]`, etc.) only gate third-party packages; media is part of the core, not an external add-on. Core packages never import `mltgnt.media`. |

## Installation

mltgnt is distributed as git tags. It is not on PyPI.

Replace `<tag>` with a tag from [GitHub releases](https://github.com/sumipan/mltgnt/releases) (for example the latest one).

```bash
# ghdag is not on PyPI either. Install it first from a git tag at or above
# the lower bound in pyproject.toml (ghdag>=0.168.0), then install mltgnt.
pip install "ghdag @ git+https://github.com/sumipan/ghdag.git@v0.168.0"

pip install "mltgnt @ git+https://github.com/sumipan/mltgnt.git@<tag>"

# Slack medium (mltgnt.media.slack)
pip install "mltgnt[slack] @ git+https://github.com/sumipan/mltgnt.git@<tag>"

# WebChat medium (mltgnt.media.webchat)
pip install "mltgnt[webchat] @ git+https://github.com/sumipan/mltgnt.git@<tag>"

# WebChat Web Push (includes the webchat dependencies and pywebpush)
pip install "mltgnt[webchat-push] @ git+https://github.com/sumipan/mltgnt.git@<tag>"

# Hub relay server (mltgnt.media.hub; mltgnt hub serve)
pip install "mltgnt[hub] @ git+https://github.com/sumipan/mltgnt.git@<tag>"

# Development tools (pytest, ruff, mypy, import-linter)
pip install "mltgnt[dev] @ git+https://github.com/sumipan/mltgnt.git@<tag>"
```

See [TESTING.md](./TESTING.md) for what tests should and should not pin.

| Item | Value |
|------|-------|
| Distribution | `mltgnt` |
| Python | `>=3.14` |
| Dependencies | `PyYAML>=6.0`, `scikit-learn>=1.0`, `numpy>=1.21`, plus `ghdag>=0.168.0` (lower bound in `pyproject.toml`; install ghdag from its git tag first, as above) |
| Extra `slack` | `slack_sdk>=3.0`, `slack_bolt>=1.18` |
| Extra `webchat` | `fastapi>=0.100`, `uvicorn>=0.20` |
| Extra `webchat-push` | `fastapi>=0.100`, `uvicorn>=0.20`, `pywebpush` (enables VAPID push when `WebChatMediaConfig.push` is configured) |
| Extra `hub` | `fastapi>=0.100`, `uvicorn>=0.20`, `PyYAML>=6.0` |
| Extra `dev` | `pytest>=7.0`, `pytest-timeout>=2.3.1`, `pytest-asyncio>=0.21`, `pytest-cov>=4.0`, `freezegun>=1.2`, `import-linter>=2.0`, `mypy>=1.10`, `ruff>=0.4` |
| Console script | `mltgnt` -> `mltgnt.cli.main:main` (`python -m mltgnt` does the same) |
| Typing | Ships `py.typed` |
| Optional, undeclared | `chromadb`: if it can be imported, memory search also queries a Chroma collection. Without it, search uses TF-IDF only |

The Slack and WebChat apps import their third-party packages lazily. The rest of `mltgnt.media` imports without the extras.

## Quick Start

Offline walkthrough (no network, no external LLM):

This example needs no LLM and no network. It loads a persona, appends an episodic memory line, and runs the work loop with a scripted LLM.

```python
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from mltgnt.agent import WorkLoopConfig, run_work_loop
from mltgnt.config import MemoryConfig
from mltgnt.memory import append_memory_entry, read_memory_tail_text
from mltgnt.persona import load_persona

root = Path(tempfile.mkdtemp())
agents = root / "agents"
agents.mkdir()
(agents / "guide.md").write_text(
    "---\npersona:\n  name: guide\n---\n## Background\n\nA calm, concise guide.\n",
    encoding="utf-8",
)

# A persona is a Markdown file with YAML frontmatter.
persona = load_persona("guide", persona_dir=agents)
print(persona.name)                              # guide

# Memory is an append-only JSONL log per persona.
memory = MemoryConfig(chat_dir=root / "chat", commit_debounce_sec=None)
append_memory_entry(
    memory,
    "guide",
    "user",
    "I prefer bullet points.",
    at=datetime(2026, 1, 1, tzinfo=UTC),
    source_tag="quickstart",
)
print(read_memory_tail_text(memory, "guide", max_bytes=4096, max_entries=5))  # ends with the entry above

# The work loop receives the LLM and the tools as plain callables.
replies = iter([
    json.dumps({"items": [{"id": "1", "title": "Look up the timezone"}]}),
    json.dumps({"thought": "look it up", "tool": "lookup", "args": {"key": "tz"}}),
    json.dumps({"thought": "done", "tool": "finish", "args": {"message": "UTC"}}),
])
outcome = run_work_loop(
    "Which timezone?",
    llm_call=lambda prompt, *, tool_result=None: next(replies),
    tools=lambda name, args: "UTC",
    cfg=WorkLoopConfig(),
)
print(outcome.status, outcome.message)           # IMPL_DONE UTC
```

A custom chat medium only needs to satisfy the `MediaClient` Protocol:

```python
from collections.abc import Mapping
from typing import Any

from mltgnt.interfaces.media import MediaClient, Status


class ConsoleMedia:
    def post(
        self,
        text: str,
        space: str,
        thread: str | None = None,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> str | None:
        print(f"[{space}] {text}")
        return "m-1"

    def update(self, message_id: str, text: str) -> bool:
        return True

    def set_status(self, message_id: str, status: Status) -> bool:
        return True

    def upload(self, path: str, space: str, thread: str | None = None) -> bool:
        return False

    def react(self, message_id: str, name: str) -> bool:
        return False


media = ConsoleMedia()
assert isinstance(media, MediaClient)            # runtime-checkable
media.set_status(media.post("hello", "general"), Status.DONE)
```

## CLI Reference

Subcommands match `argparse` in `src/mltgnt/cli/`. The CLI is defined in `src/mltgnt/cli/main.py` (`run`), `src/mltgnt/cli/memory.py` (`memory dream show`, `memory dream forget`, `memory migrate`), `src/mltgnt/cli/skill.py` (`skill lint`, `skill explain`, `skill catalog`), `src/mltgnt/cli/schedule.py` (`schedule run-once`), `src/mltgnt/cli/hub.py` (`hub serve`), and `src/mltgnt/cli/schema.py` (`schema show`). Running `mltgnt` with no subcommand prints help and exits with `0`. An unknown option or a missing required argument on any subcommand prints `error[USAGE_INVALID]: <message>` and `hint: run '<command> --help'` on stderr (no usage text) and exits with `2`.

| Command | Purpose |
|---------|---------|
| `mltgnt run` | Start host-provided daemon components under a PID lock |
| `mltgnt schedule run-once` | Run one scheduled job once, the same way the scheduler runs it, without writing daemon state |
| `mltgnt memory dream show` | Print a persona's dream summary |
| `mltgnt memory dream forget` | Delete one category from a persona's dream summary |
| `mltgnt memory migrate` | Migrate a memory store to the current storage format |
| `mltgnt skill lint` | Validate `SKILL.md` files under a skills tree |
| `mltgnt skill explain` | Parse a result file against a skill's declarations |
| `mltgnt skill catalog` | Build a markdown table of skills from git history at a revision |
| `mltgnt hub serve` | Run the multi-host hub relay server from a YAML config |
| `mltgnt schema show` | Print a bundled JSON Schema (skill-frontmatter, hub-server-config, persona-frontmatter, schedule) |

### `mltgnt run`

Imports `MODULE` and calls `FUNCTION()`, which returns a list of `DaemonComponent` objects. `DaemonRunner` then runs them under a PID lock until SIGINT or SIGTERM arrives.

| Option | Required | Default | Description |
|--------|----------|---------|-------------|
| `--components MODULE:FUNCTION` | yes | - | Component factory, for example `myhost.daemon:components` |
| `--pid-file PATH` | no | `/tmp/mltgnt_daemon.pid` | PID lock file (held with an exclusive file lock while the daemon runs; a file left by a crashed daemon does not block a new start) |

| Exit code | Meaning |
|-----------|---------|
| `0` | Normal shutdown |
| `1` | Any other `MltgntError` |
| `2` | `ConfigError`: `--components` is not in `module:function` form, the module cannot be imported, or the attribute is missing or not callable |
| `3` | `DependencyError`: another process holds the PID lock |

### `mltgnt schedule run-once`

Imports `MODULE` and calls `FUNCTION()`, which returns an unstarted `PersonaScheduler` (not the list of `DaemonComponent` objects that `mltgnt run --components` returns). The command resolves the job by `job_id` from the same schedule definition the daemon uses and runs it once via `PersonaScheduler.run_once`. A malformed, unimportable, missing or non-callable `--scheduler` factory raises `ConfigError` (`CONFIG_INVALID`, exit `2`) whose message names `--scheduler`.

| Argument / option | Required | Description |
|-------------------|----------|-------------|
| `job_id` | yes | Job id from the schedule definition |
| `--scheduler MODULE:FUNCTION` | yes | Factory returning an unstarted `PersonaScheduler` |
| `--notify` | no | Post notifications the same way as the daemon scheduler |
| `--json` | no | Print a single JSON object on stdout |

Jobs with `enabled: false` still run. The command does not write running markers (`running/`), daily outcome markers (`done/`, `failed/`, `skipped/`), `planned/`, or interval last-run state. It does not fire chained downstream jobs; `chain_every_run` jobs run without upstream output. Without `--notify`, nothing is posted and nothing is written to memory. Before running, the command applies the daemon's startup checks to this one job (missing declaration receivers and unchecked `requires`).

Text output prints `outcome: <ok|skipped|failed>`, then optional `status:` and `code:` lines when set, a blank line, then the body on `ok` or `detail` otherwise. With `--json`, stdout is one object with `job_id`, `outcome`, `status`, `code`, `body`, `detail`, `declarations` (each entry has `name`, `mark`, `raw`), and `exit_code`.

| Exit code | Meaning |
|-----------|---------|
| `0` | `ok` when status is not `ALREADY_APPLIED`, or `skipped` |
| `1` | `ok` with status `ALREADY_APPLIED`. `MltgntError` codes `SCHEDULE_JOB_NOT_FOUND` (unknown job id) and `SCHEDULE_JOB_RUNNING` (running marker present). Missing declaration receivers (`DeclarationError`) |
| `2` | `ConfigError`: invalid `--scheduler` form, import, attribute, or non-callable factory; factory return value is not a `PersonaScheduler`; `SKILL_REQUIRES_UNCHECKED`; schedule definition cannot be loaded. `failed` with code `INVALID_STATE` |
| `3` | `failed` with code `CONTRACT_VIOLATION` |
| `64` | Any other `failed` outcome |

`cli/main.py` prints `error[CODE]: ...` and an optional `hint:` line on stderr for errors, the same way as `mltgnt run`.

### `mltgnt memory dream show`

Prints each section of `<chat-dir>/<persona>/memory/dream.json` as `=== <category> (source_entries: N) ===`, followed by the section content.

| Argument / option | Required | Description |
|-------------------|----------|-------------|
| `persona` | yes | Persona name (a directory name under `--chat-dir`) |
| `--chat-dir PATH` | yes | Parent directory of the persona directories |

Exits with `0`. If no summary exists, it prints a notice and still exits with `0`.

### `mltgnt memory dream forget`

Deletes one category from the dream summary and rewrites `dream.json`.

| Argument / option | Required | Description |
|-------------------|----------|-------------|
| `persona` | yes | Persona name (a directory name under `--chat-dir`) |
| `--category NAME` | yes | Category to delete |
| `--chat-dir PATH` | yes | Parent directory of the persona directories |

Exits with `0` on success. Exits with `1` and prints `error[DREAM_NOT_FOUND]` if the summary does not exist, or `error[DREAM_CATEGORY_NOT_FOUND]` (the hint lists the existing categories) if the category does not exist.

### `mltgnt memory migrate`

Migrates episodic and semantic JSONL under `--chat-dir` to the current storage format.

| Argument / option | Required | Description |
|-------------------|----------|-------------|
| `--chat-dir PATH` | yes | Memory store directory (parent of persona memory) |
| `--timezone NAME` | yes | IANA timezone for timestamps stored without one (for example `Asia/Tokyo`) |
| `--dry-run` | no | Report counts without writing |
| `--skip-unreadable` | no | Move unreadable lines to `<file>.unreadable.jsonl` instead of stopping |

Exits with `0` on success. An invalid timezone raises `ConfigError` and prints `error[CONFIG_INVALID]` (exit code `2`). A missing `--chat-dir` directory prints `error[MEMORY_STORE_NOT_FOUND]` (exit code `1`).

### `mltgnt skill lint`

Walks `SKILLS_DIR` for `SKILL.md` files, validates frontmatter, and prints one `error:` line per issue. Exit code `1` when any error line is printed, `0` when none. Rule V13 is not reported. V15 (`produces.status_markers` shape) and V16 (reserved name `PIPELINE_STATUS` in declarations) make a skill unloadable. When no `SKILL.md` is found, raises `ConfigError` (exit code `2`).

| Argument | Required | Description |
|----------|----------|-------------|
| `SKILLS_DIR` | yes | Root directory to search for `SKILL.md` files |

### `mltgnt skill explain`

Reads `SKILL_DIR/SKILL.md` and parses `--result PATH` the way a scheduled skill run would, then prints JSON with `body`, `status`, `declarations` (`name`, `payload`, `mark`), and `violations`. Exit code stays `0` even when violations are present. Missing or unreadable `SKILL.md` or result file raises `ConfigError` (exit code `2`).

| Argument / option | Required | Description |
|-------------------|----------|-------------|
| `SKILL_DIR` | yes | Skill directory containing `SKILL.md` |
| `--result PATH` | yes | Path to a result markdown file |

### `mltgnt skill catalog`

Reads the skills under `SKILLS_DIR` from git history at `--rev` and prints a markdown table of them.

| Argument / option | Required | Default | Description |
|-------------------|----------|---------|-------------|
| `SKILLS_DIR` | yes | - | Skills directory path relative to `--repo` |
| `--repo PATH` | no | `.` | Git repository path |
| `--rev REV` | no | `HEAD` | Revision to read |
| `--issue-repo OWNER/REPO` | no | - | Repository for bare `#N` issue references |
| `--titles PATH` | no | - | JSON object file mapping `OWNER/REPO#N` to issue titles |
| `--out PATH` | no | - | Write markdown to this file instead of stdout |

| Exit code | Meaning |
|-----------|---------|
| `0` | Success |
| `1` | Catalog build failure (for example `--repo` is not a git work tree), printed as `error[<its code>]` with its hint |
| `2` | `ConfigError`: the `--titles` file cannot be read, is not valid JSON, or is not a JSON object |

### `mltgnt hub serve`

Loads a hub server YAML config and runs the FastAPI relay (requires the `hub` extra).

| Argument | Required | Description |
|----------|----------|-------------|
| `config` | yes | Path to hub server YAML (`store_dir`, `rooms`, `token_env`, optional `guard` / `ttl_days`) |

Loads YAML via `load_server_config` (see `HubServerConfig`: `store_dir`, `host` default `127.0.0.1`, `port` default `8790`, `rooms`, `token_env` host→env-var map, optional `guard`, `ttl_days` default `7`). Bearer tokens are read from the environment variables named in `token_env` (values are never stored in the YAML). Run `mltgnt schema show hub-server-config` to print the JSON Schema with the allowed keys.

| Exit code | Meaning |
|-----------|---------|
| `0` | Normal shutdown (SIGINT / SIGTERM) |
| `2` | `ConfigError` (missing token env, invalid rooms, bad YAML, and similar) |
| `3` | `ImportError` when `fastapi` / `uvicorn` are not installed, or `DependencyError` from the server (`pip install 'mltgnt[hub]'`) |

### `mltgnt schema show`

Prints a bundled JSON Schema to stdout as JSON and exits `0`.

| Argument | Required | Description |
|----------|----------|-------------|
| `NAME` | yes | `skill-frontmatter` (SKILL.md frontmatter), `hub-server-config` (hub server YAML for `mltgnt hub serve`), `persona-frontmatter` (persona Markdown frontmatter), or `schedule` (schedule YAML for `PersonaScheduler`) |

## Public API

Symbols below are derived from package `__all__` lists under `src/mltgnt/`.

### Top level: `mltgnt.__all__`

`mltgnt.__all__` is empty (since v0.150.0). The package root exports no public names. Import every name from its subpackage, as listed in the sections below.

`mltgnt.__version__` (`str`) is the installed distribution version, `"0.0.0"` when package metadata is unavailable.

### `mltgnt.agent`

#### Work loop

`run_work_loop` runs a multi-step task. It first asks the LLM for a plan, then loops: each step calls the LLM with the full tool trace, runs the chosen tool, and retries with Reflexion when results look like failures or repeats, up to `max_reflexions`. The loop ends when the LLM calls the terminal tool `FINISH_TOOL` (`"finish"`, import from `mltgnt.agent.work_loop`).

```python
from mltgnt.agent import WorkLoopConfig, run_work_loop

outcome = run_work_loop(
    order_text,
    llm_call=my_llm_call,                 # LLMCaller; may raise WorkLoopDeadline
    tools=my_tools,                       # ToolExecutor
    cfg=WorkLoopConfig(max_iterations=40, max_reflexions=5, tool_skills=("my-skill",)),
    events_sink=print,                    # optional; receives event dicts
    skill_runner=my_skill_runner,         # optional SkillRunner, e.g. GhdagSkillRunner
    parent_correlation_id="loop-uuid",
)
print(outcome.status, outcome.reason, outcome.message, outcome.artifacts)
```

| Name | Kind | Contract |
|------|------|----------|
| `run_work_loop` | function | `(order_text, *, llm_call, tools, cfg, events_sink=None, skill_runner=None, parent_correlation_id=None) -> WorkLoopOutcome` |
| `WorkLoopConfig` | frozen dataclass | `max_iterations=40`, `max_reflexions=5`, `tool_skills=()` (skills that the `run_skill` tool may call) |
| `WorkLoopOutcome` | frozen dataclass | Import from `mltgnt.agent`. `status` (a `WorkLoopStatus`), `reason`, `message`, `artifacts`, `plan`, `trace` |
| `WorkLoopStatus` | `StrEnum` | Import from `mltgnt.agent`. `IMPL_DONE`, `IMPL_FAILED`, `BLOCKED`; each member equals its plain string |
| `WorkLoopDeadline` | exception | The host's `llm_call` raises it when the time budget runs out. The loop then returns `BLOCKED` |
| `FINISH_TOOL` | constant | `"finish"`. Import from `mltgnt.agent.work_loop`. Its args `message` and `artifacts` become `WorkLoopOutcome.message` and `WorkLoopOutcome.artifacts` |
| `SkillRunner` | Protocol | `(skill_name, arguments, *, parent_correlation_id) -> Outcome` |
| `GhdagSkillRunner` | class | `(skills, persona, *, engine, model, jobs_dir, exec_done_dir, timeout, permission_by_skill=None, persona_dir=None, enqueue=...)`. A `SkillRunner` that renders the skill with `mltgnt.skill.run` and submits it through an `Outcome`-returning callable; the default calls `run_job` |
| `run_skill_contract` | function | `(skills) -> str`. Prompt text that describes the `run_skill` tool. Returns `""` for an empty list |
| `is_plan_prompt` | function | `(prompt) -> bool`. `True` for the planning prompt that `build_plan_prompt` produces |

| `status` | `reason` |
|----------|----------|
| `IMPL_DONE` | `finished` |
| `IMPL_FAILED` | `llm_failed` |
| `BLOCKED` | `deadline_before_plan`, `deadline`, `max_iterations`, `reflexion_exhausted`, `unparseable_response` |

`events_sink` receives `work_loop_plan_failed` and `work_loop_step` events (`step`, `tool`, `args` and `result_head` truncated to 200 characters, `plan` progress). If the sink raises, the error is logged and ignored.

#### Other agent names

| Names | Purpose |
|-------|---------|
| `LLMCaller`, `ToolExecutor`, `parse_plan`, `build_plan_prompt` | Callable types for LLM and tool execution, and plan JSON helpers (`parse_plan` raises `ValueError`) |

#### Persona turn handler

Import from `mltgnt.agent.persona_turn` (not re-exported from `mltgnt.agent.__all__`):

| Names | Purpose |
|-------|---------|
| `PersonaTurnConfig`, `PersonaTurnHandler`, `RewriteRequest` | One-turn persona flow: load persona, assemble memory and history, run the LLM via `run_job` (through the `enqueue` hook), optionally record episodes, return `TurnResult` |

`PersonaTurnConfig` fields: `persona_dir`, `jobs_dir`, `exec_done_dir`, optional `memory` (`MemoryConfig`), `timeout_sec` (default `300`), `history_turns` (`20`), `core_max_bytes` (`4096`), `thread_tail_entries` (`0`), `recent_scope` (`"thread"` \| `"peer"` \| `"persona"`), `recent_hours` (`48`), `recent_entries` (`12`), `recent_per_thread_entries` (`4`), optional `permission`, `max_rewrites` (`0`), optional `core_heading`, `thread_tail_heading`, `recent_heading`.

`PersonaTurnHandler` hooks include `resolve_persona`, `instruction`, `extend_prompt`, `postprocess`, `before_llm`, `on_error`, `should_record`, `episode_id`, `resolve_space`, `memory_dir` (**Unreleased**), `enqueue`, and `now`; each `RewriteRequest` carries `fallback` and optional `then` (**Unreleased**).

`resolve_persona(turn)` may return a persona stem (`str`) or a path to a persona Markdown file (`pathlib.Path`) (**Unreleased**). `memory_dir(persona_stem) -> Path | None` overrides where episodic memory is read and written for that turn (**Unreleased**).

`postprocess` may return a `TurnResult`, text, or `RewriteRequest(addendum, fallback, then=...)`. Rewrites run at most `PersonaTurnConfig.max_rewrites` times; the default `0` skips rewrites and uses `fallback` immediately when a `RewriteRequest` is returned. On LLM failure during a rewrite, `fallback` is used as well. `fallback` may be a `TurnResult`, text, or a callable returning either (**Unreleased**). When `then` is set, a successful rewrite applies `then(turn, content)` instead of `postprocess` (**Unreleased**).

### `mltgnt.bridges`

| Names | Purpose |
|-------|---------|
| `run_job`, `run_job_with_reply` | Import from `mltgnt.bridges.ghdag_bridge`. Enqueue one ghdag order, wait, and return a structured `Outcome` (and optional ghdag reply metadata) |
| `call_llm` | Import from `mltgnt.bridges.llm_adapter`. `(prompt, *, engine="", model="", timeout=120)`. One text call through ghdag |
| `md_read`, `md_write` | Import from `mltgnt.bridges.files_adapter`. Wrappers around `ghdag.files` |
| `ghdag_bridge`, `llm_adapter`, `files_adapter`, `audit_adapter` | Submodules. `mltgnt.bridges.__all__` is exactly `ghdag_bridge`. `files_adapter.commit(paths, message, *, sink="memory", trailers=None)` commits through a ghdag VCS sink |

| Name | Kind | Signature / fields | Defined in |
|------|------|--------------------|------------|
| `run_job` | function | `(prompt, engine, model, timeout, idempotency_key, jobs_dir, exec_done_dir, correlation_id=None, parent_correlation_id=None, request_id=None, permission=None, order_builder=None, task_timeout_sec=None) -> Outcome` | `mltgnt.bridges.ghdag_bridge` |
| `run_job_with_reply` | function | Same arguments as `run_job` plus `env_passthrough` and `skip_if_paused`; returns `(Outcome, reply)` with the same `Outcome` as `run_job` | `mltgnt.bridges.ghdag_bridge` |

`run_job`, `run_job_with_reply` and `wait_job` strip trailing `PIPELINE_STATUS` lines from a successful body and map the status word onto `Outcome` (see [`mltgnt.skill.signals`](#mltgntskillsignals)); `run_job(...)` equals `run_job_with_reply(...)[0]`. On duplicate `idempotency_key`, both return `Outcome.skipped("DUPLICATE")`. Other `Outcome.skipped` codes include `SKIPPED` from reserved status lines. `Outcome.failed` codes from ghdag tasks include `TIMEOUT`, `FAILED_EXIT`, `EMPTY_RESULT`, `ENGINE_ERROR`, `REJECTED` (ghdag rejected the task), `INVALID_STATE`, and `OTHER`. When `timeout` expires, `run_job` / `run_job_with_reply` return `failed("TIMEOUT", detail)` where `detail` is `timeout (<N>s)` and may append `; cancel failed: <error>` after mltgnt asks ghdag to cancel via `<jobs>/cancel/<uuid>` (`<jobs>` is the parent of `exec_done_dir`). `task_timeout_sec` is passed to ghdag as the per-task execution limit; `None` keeps the host default.

### `mltgnt.persona`

| Names | Purpose |
|-------|---------|
| `Persona`, `list_personas`, `load_persona`, `run_persona_prompt` | `mltgnt.persona.__all__` |
| `PersonaValidationError` | See [Error Reference](#error-reference) |

| Name | Kind | Signature / fields | Defined in |
|------|------|--------------------|------------|
| `Persona` | dataclass | `name`, `fm`, `sections`, `body`, `path`, `weight_map` | `mltgnt.persona` |
| `load_persona` | function | `(name, *, persona_dir=None, config=None) -> Persona` | `mltgnt.persona` |
| `list_personas` | function | `(persona_dir, exclude_stems=None) -> list[str]` | `mltgnt.persona` |
| `run_persona_prompt` | function | `(persona_name, prompt, persona_dir=None, timeout=120, memory=None) -> str` | `mltgnt.persona` |

`run_persona_prompt` uses the persona's `engine`. If the persona does not set one, it uses `mltgnt.persona.schema.system_default_engine()`.

Persona section headings are canonical English (`Background`, `Values`, `Reaction patterns`, `Tone`, `Output format`, `Light`, `Heavy`, `Reference`, `Triage`). Localized legacy headings are recognized only through `LanguagePack.persona_section_aliases`. The default `EN` pack defines no aliases. See [LanguagePack](#languagepack).

### `mltgnt.memory`

`mltgnt.memory.__all__` (10 names):

| Group | Names |
|-------|-------|
| Episodic log | `append_memory_entry`, `append_turn_episodes`, `read_memory_tail_text`, `memory_file_path`, `persona_memory_lock`. Optional `at` (`datetime` with timezone) sets the stored timestamp on `append_memory_entry` and `append_turn_episodes` instead of `now` (**Unreleased**). Optional `peer` on append marks the conversational counterparty on both user and assistant lines |
| Context | `build_memory_context` |
| Entries | `MemoryEntry`, `parse_jsonl`, `serialize_entry` |
| Tools | `MemoryToolExecutor` |

Import elsewhere when needed: `read_memory_preferences` (`mltgnt.memory.api`); `read_memory_with_sufficiency_check`, `read_memory_iterative` (`mltgnt.memory.search`); `thread_tail_text`, `recent_episodes_text` (`mltgnt.memory.context`); `flush_memory_commits`, `format_timestamp`, `entry_to_json`, `to_storage_datetime`, `DEFAULT_COMMIT_DEBOUNCE_SEC`, `judge_for_discover` (`mltgnt.memory`); `score_entries`, `ScoredEntry` (`mltgnt.memory.scoring`; loads numpy); optional Chroma helpers `get_collection`, `query_similar`, `upsert_entry` (`mltgnt.memory._chroma`; `get_collection` returns `None` when `chromadb` is not installed); `MEMORY_CORRUPT_THRESHOLD_BYTES` (`mltgnt.memory.api`).

Memory submodules that declare their own `__all__`:

| Module | Names | Purpose |
|--------|-------|---------|
| `mltgnt.memory.semantic` | `SemanticStore`, `KINDS` | `SemanticStore(path, *, persona_stem, commit_debounce_sec=None)` over `semantic.jsonl`. Kinds: `fact`, `preference`, `commitment`, `caveat`, `self`, `reflection` |
| `mltgnt.memory.context` | (empty `__all__`; import names from the module) | Deterministic assembly of semantic core plus episodic tail / cross-thread recent text (no LLM) |
| `mltgnt.memory.turn_records` | (no `__all__`; import from the module) | Dedupe keys and tool-trace formatting for turn records |
| `mltgnt.memory.scoring` | `ScoredEntry`, `score_entries` | Relevance scoring; importing it loads numpy |
| `mltgnt.memory.tools` | `MigrationGuardedMemoryToolExecutor`, `build_memory_gate` | `mltgnt.memory.tools.__all__` |
| `mltgnt.memory.reflect_job` | `load_reflect_state` | `.reflect-state.json` loader for the reflection job (no LLM) |
| `mltgnt.memory.core_render` | `render_core` | `render_core(entries, *, max_bytes=4096, heading="## Memory")` |

The cross-thread section of `build_memory_context` accepts optional `recent_peer` (only episodic lines whose `MemoryEntry.peer` matches) and `recent_per_thread_entries` (cap how many lines per thread before the global `recent_entries` tail). The same knobs exist on `recent_episodes_text` as `peer` and `per_thread_entries`.

| What the prompt gets | Arguments | When to use |
|---|---|---|
| Core + this thread | `recent_hours=0` (default) | Default. Nothing from other threads |
| + other threads with the same participant | `recent_hours>0`, `recent_entries>0`, `recent_peer=<turn.author_id>` | Several people talk to the same persona |
| + all other threads | `recent_hours>0`, `recent_entries>0`, `recent_peer=None` | A single person uses the persona |

When `recent_peer` is omitted, every other thread within the time window is eligible. Hosts shared by multiple people should pass `recent_entries=0` when `author_id` is missing on a turn, so unrelated peers do not leak into the prompt.

### `mltgnt.skill`

`mltgnt.skill.__all__`: `discover`, `load`, `missing_requires`, `run`, `SkillMeta`.

| Names | Purpose |
|-------|---------|
| `discover`, `load` | Find and parse skill files |
| `missing_requires` | `(skills: dict[str, SkillMeta], *, provided: Collection[str]) -> dict[str, list[str]]`. Skills whose `SkillMeta.requires` capabilities are not in `provided` |
| `run` | `(skill, persona, arguments, chat_input, extra_context=None) -> SkillRunResult`. Substitutes `$ARGUMENTS`, `$PERSONA`, `$SKILL_DIR`, `$REPO_ROOT`, `$0`, `$1`, ..., plus `$KEY` for each name in `get_skill_config().passthrough_env` (environment value, empty when unset; built-ins win). Other `$KEY` stay as is. `$REPO_ROOT` is replaced with `get_host_roots().host` (empty when host roots are not set); `ConfigError` `ENV_REMOVED` is raised when host roots are not set, the body uses `$REPO_ROOT`, and the `REPO_ROOT` environment variable is non-blank |
| `SkillMeta` | Import from `mltgnt.skill` |

SKILL.md frontmatter `requires` lists the host capabilities a skill needs, as a list of non-empty strings (for example `requires: [slack_post, web_fetch]`). Duplicates are dropped in order. A missing or `null` value becomes `[]`. Any other shape (a string, a mapping, an empty string item) raises `ValueError` while parsing the frontmatter, and `discover` logs a warning and skips that skill. The parsed list is `SkillMeta.requires`. `mltgnt.skill.missing_requires(skills, *, provided)` returns, for each skill with unmet needs, the names not in `provided`; skills whose needs are all met are omitted. Hosts call it after `discover` to refuse or hide skills they cannot serve.

Scheduled and delegated skill execution goes through `run_skill` in `mltgnt.scheduler.actions.skill` (not re-exported from `mltgnt.skill`); it returns `Outcome`.

### `mltgnt.skill.outcome`

Import from `mltgnt.skill.outcome`; it is the only import path for `Outcome`.

`Outcome` is a frozen dataclass with fields `outcome`, `body`, `status`, `code`, `detail`, and `declarations`. Build instances with `Outcome.ok(body, status=..., declarations=...)`, `Outcome.skipped(code)`, and `Outcome.failed(code, detail)`. Invalid field combinations raise `ValueError`. `code` values match `[A-Z][A-Z0-9_]*`.

| `outcome` | Fields set | Meaning |
|-----------|------------|---------|
| `ok` | `body`, `status`, `declarations` (no `code`) | Finished. `status` is the trailing status word when present, else `None` |
| `skipped` | `code` only (no `body`) | Nothing to do |
| `failed` | `code`, `detail` (no `body`) | Failed |

`Outcome` is returned by `run_job`, scheduled `run_skill`, `PersonaScheduler` custom `actions`, and `SkillRunner`.

### `mltgnt.skill.signals`

Import from `mltgnt.skill.signals`.

| Name | Signature | Returns |
|------|-----------|---------|
| `split_signals` | `(text, meta) -> SignalSplit` | `body`, `status`, `declarations`, `violations` |
| `split_status_lines` | `(text, status_markers) -> StatusSplit` | `body`, `status`, `violation` |

Status lines are trailing `PIPELINE_STATUS: <WORD>` rows (blank lines before them are skipped). When several appear, the last word wins; prose after the word is moved onto the body tail. Lines in the middle of the body stay in the body.

Declaration lines are `<NAME>: <payload>` for names declared in `SKILL.md` `declarations`; they are stripped wherever they appear in the text. For `payload: none` the colon may be omitted.

When `produces.status_markers` lists words, P3 applies if no status line is present and P4 if the word is not declared (reserved words count). With no markers declared, these checks are skipped.

Reserved status words work without a declaration:

| Line | `Outcome` |
|------|-----------|
| `PIPELINE_STATUS: SKIPPED` | `skipped("SKIPPED")` (body discarded) |
| `PIPELINE_STATUS: INVALID_STATE` | `failed("INVALID_STATE", body)` |
| `PIPELINE_STATUS: REJECTED` | `ok(body, status="REJECTED")` (not a failure; distinct from ghdag `failed("REJECTED")`) |
| `PIPELINE_STATUS: ALREADY_APPLIED` | `ok(body, status="ALREADY_APPLIED")` |

In `run_skill`, declaration lines on output that ends with a reserved status word are stripped and not executed.

### `mltgnt.skill.declarations`

Not re-exported from `mltgnt.skill`; import from `mltgnt.skill.declarations` for SKILL.md declaration lines (split, validate, and run handler scripts).

| Names | Purpose |
|-------|---------|
| `DeclaredLine`, `DeclarationResult`, `DeclarationError` | Parsed declaration rows, run outcome, and validation errors (`DeclarationError` is a `MltgntError`) |
| `split_declarations`, `check_declarations`, `run_declaration` | Split prompt text into declarations, lint them, and execute one declaration |
| `parse_declaration_item`, `parse_declarations_frontmatter` | Parse `Declaration` entries from skill frontmatter |
| `resolve_run_argv`, `is_path_like_arg` | Resolve handler argv relative to the skill directory |

Declarations with a `run` command are executed by mltgnt; handler stdout is appended to the skill body. Declarations without `run` stay on `Outcome.declarations` and, for scheduled jobs, are delivered to `PersonaScheduler(declaration_receivers={name: fn})` as `fn(job, line)` before daily state is written. Declarations without `run` cannot set `approval: true` or `needs`.

A declaration with `approval: true` (it needs `run`) is not executed until it is approved: `run_declaration` returns `needs_approval` unless `approved=True`. The `patrol` action asks for the approval in its post; see [Scheduler jobs](#scheduler-jobs).

### `mltgnt.routing`

| Names | Purpose |
|-------|---------|
| `SpacePersonaEntry`, `load_channel_persona_map` | `mltgnt.routing.__all__` — persona roles per space from persona frontmatter |
| `resolve_persona`, `find_observers_in_space`, `detect_nickname` | `mltgnt.routing.channel_router` |
| `extract_triage_section`, `prepare_profile_for_triage`, `TRIAGE_PROFILE_MAX_CHARS` (`6000`) | `mltgnt.routing.triage` |
| `AgenticSkillDiscoverer`, `DiscoverResult` | `mltgnt.routing.agentic_discover` |

### `mltgnt.conversation`

| Names | Purpose |
|-------|---------|
| `configure` | `(ConversationConfig)`. The only supported way to inject conversation-layer storage paths and thresholds. It forwards to `thread_queue`, `session_store`, `thread_index`, `thread_persona_store`, and `session_compact`; those submodules no longer export `configure` in their `__all__` lists (**Unreleased**) |
| `TurnInput`, `TurnResult`, `Attachment`, `HistoryMessage` | Import from `mltgnt.interfaces.turn`. `TurnInput.author_id` is the medium-specific id of whoever wrote this turn's text (from `MediaEvent.author` or the drained inbox) |
| `thread_queue`, `session_store`, `session_compact`, `thread_index`, `thread_persona_store` | Submodules: per-conversation queue (`drained_attachments` collects image metadata; `drained_author` picks a single inbox author for `author_id`), session ledger, log compaction, thread index, and persona bindings |

### `mltgnt.scheduler`

| Names | Purpose |
|-------|---------|
| `PersonaScheduler`, `ScheduleJob`, `atomic_write_text`, `load_schedule_jobs` | `mltgnt.scheduler.__all__`. `PersonaScheduler` runs YAML-defined jobs. See [Scheduler jobs](#scheduler-jobs) |

| Name | Kind | Signature / fields | Defined in |
|------|------|--------------------|------------|
| `PersonaScheduler` | class | `(slack, *, config=None, state_dir=None, yaml_path=None, salt="", timezone=None, jobs=None, notify_channel_resolver=None, default_slack_post_kwargs=None, default_post_kwargs=None, persona_post_kwargs_resolver=None, persona_post_display=False, repo_root=None, persona_dir=None, append_memory_fn=None, actions=None, memory_config=None, turn_handler=None, state_keep_days=30, declaration_context=None, declaration_receivers=None)`. `slack` is a `MediaClient`. Unless you pass `config=SchedulerConfig(...)`, you must pass `state_dir` (or get it from `config.state_dir`). You must pass `yaml_path`, `config.schedule_yaml`, or `jobs=[...]`; when `jobs` is set, `yaml_path` may stay unset. Missing required paths raise `ConfigError` at construction time (there are no default state or schedule file paths). The scheduler uses `timezone`, otherwise `config.timezone`; when neither is given, or the name is empty or not an IANA zone, it raises `ConfigError` at construction. `turn_handler` runs `action: turn` jobs. `declaration_context` supplies context keys for `run` declarations; `declaration_receivers` handles declarations without `run`. Every post goes through `MediaClient.post`. Display options resolved by the scheduler (`persona_post_kwargs_resolver`, `persona_post_display`, `default_slack_post_kwargs`, `default_post_kwargs`) are passed as `extra`; `thread_ts` becomes the `thread` argument; `notify_silent: true` adds `"silent": True`. The client must accept those keys (`SlackClient` accepts `username`, `icon_emoji`, `icon_url`; `HubClient` rejects them and the post fails). | `mltgnt.scheduler` |
| `ScheduleJob` | dataclass | See [Scheduler jobs](#scheduler-jobs). Build one with `ScheduleJob.from_dict(raw, default_timezone=...)` (`default_timezone` is required; `timezone` is a required keyword when you call `ScheduleJob(...)` directly) | `mltgnt.scheduler` |
| `load_schedule_jobs` | function | `(yaml_path, *, default_timezone) -> list[ScheduleJob]`, with `default_timezone` required. Raises `ScheduleConfigError` | `mltgnt.scheduler` |

Once per calendar day, `PersonaScheduler(state_keep_days=30)` deletes state files named `<job_id>_<YYYY-MM-DD>.<ext>` whose date is older than `state_keep_days` days. Files whose date does not parse, and the interval directory, are left alone. A `state_keep_days` below `1`, or any other prune failure, is logged as a warning and does not stop the tick.

### `mltgnt.daemon` and `mltgnt.config`

| Package | Names |
|---------|-------|
| `mltgnt.daemon` | `DaemonComponent` (`mltgnt.daemon.__all__`). Long-running processes use the CLI `mltgnt run` |
| `mltgnt.config` | `ConversationConfig`, `HostRoots`, `MemoryConfig`, `NotesCommitConfig`, `PersonaConfig`, `SchedulerConfig`, `SkillConfig`, `set_host_roots`, `set_notes_commit_config`, `set_skill_config` (`__all__`); `DEFAULT_WEIGHT_MAP`, `get_host_roots`, `get_notes_commit_config`, and `get_skill_config` are also importable |
| `mltgnt.config.language` | `LanguagePack`, `EN`, `get_language_pack`, `set_language_pack`. The last three can also be imported from `mltgnt.config` |

`mltgnt.daemon.__all__` is exactly `DaemonComponent`.

### `mltgnt.interfaces`

Dependency-free DTOs and Protocols that every layer shares.

| Module | Names |
|--------|-------|
| `mltgnt.interfaces` | `PersonaProtocol` |
| `mltgnt.interfaces.types` | `ChatInput`, `ChatOutput`, `Message` |
| `mltgnt.interfaces.turn` | `TurnHandler`, `TurnInput`, `TurnResult`, `Attachment`, `HistoryMessage` |
| `mltgnt.interfaces.hub` | `HubAddress`, `HubDisplay`, `HubMessage`, `HubTransport` |
| `mltgnt.interfaces.id_map` | `resolve`, `storage_key`, `to_conversation_id` |
| `mltgnt.interfaces.media` | `Status`, `MediaClient` |

| Name | Kind | Signature / fields | Defined in |
|------|------|--------------------|------------|
| `ChatInput` | dataclass | `source`, `session_key`, `messages`, `persona_name=""`, `model=None`, `context_files=[]`, `context_memory_excerpt=None`, `context_memory_preferences=None` | `mltgnt.interfaces.types` |
| `ChatOutput` | dataclass | `content`, `persona_name`, `timestamp`, `session_key` | `mltgnt.interfaces.types` |
| `Message` | TypedDict | `role`, `content` | `mltgnt.interfaces.types` |
| `PersonaProtocol` | Protocol | Structural persona type. `Persona` satisfies it | `mltgnt.interfaces.persona` |

| Name | Contract |
|------|----------|
| `Status` | `str` Enum: `RECEIVED`, `WORKING`, `DONE`, `FAILED`, `CANCELLED`. The values are the lowercase names |
| `MediaClient` | `post(text, space, thread=None, *, extra=None) -> str \| None`, `update(message_id, text) -> bool`, `set_status(message_id, status) -> bool`, `upload(path, space, thread=None) -> bool`, `react(message_id, name) -> bool`. Failures return `None` or `False` instead of raising |
| `HubDisplay` | `name`, `icon_url` (optional). Self-declared sender presentation on hub envelopes; not used for routing or auth. `from_mapping` / `to_mapping` round-trip JSON |
| `HubMessage` | Envelope with `display: HubDisplay \| None` on outbound rows |

### `mltgnt.media`

`mltgnt.media` re-exports the names in `mltgnt.media.__all__` (does not import `media.slack` / `media.webchat` at package import time). Slack and WebChat adapters are still imported from their subpackages below.

Import these names from `mltgnt.media`:

| Name | Purpose |
|------|---------|
| `MediaEvent` | `MediaEvent(space_id, conversation_id, message_id, author, text, attachments=(), raw=None)` |
| `MediaConfig` | See [Media settings](#media-settings) |
| `MediaBridge` | `MediaBridge(client, handler, config, hooks=None, *, pending_prefix="pending-")`. `handle_event(event, *, auto_reply=True)` runs one turn and either posts a reply or records a pending task. With `auto_reply=False` only the `on_inbound` hooks run and no turn starts. `deliver_result(uid, body, *, post_options=None)` posts the result of a delegated task. `MediaBridge.release(space, conversation_id) -> None` releases a conversation left `running` after the host process restarted: it drains the messages queued for it and runs them as the next turn. Do not call it while a turn is running on that conversation |
| `MediaBridgeComponent` | `(start, *, mode, backoff_sec, on_exit=None)`. Runs `start` in a process or a thread and restarts it with backoff |
| `HookRegistry` | Turn hooks, run in registration order. A hook that raises is logged and skipped. Callbacks: `on_inbound(event) -> bool` (`True` stops the turn), `before_dispatch(turn) -> TurnInput`, `after_post(result, message_id)`, `on_result(uid, body)` |
| `is_cancel_request` | Cancel-word detection. Defined in `mltgnt.config.language`. |
| `id_map` | The module `mltgnt.interfaces.id_map`: `to_conversation_id`, `resolve`, `storage_key`. Converts between a conversation id and `(space, thread)` |
| `record_thread_replies` | `record_thread_replies(inbox_dir) -> OnInbound`. Returns an inbound hook that appends human thread replies under `inbox_dir`. |
| `sanitize_result_body` | Cleans a result before it is posted |
| `strip_leading_paragraphs` | Cleans a result before it is posted |
| `dedupe_trailing_repeated_block` | Cleans a result before it is posted |
| `extract_final_assistant_text` | Cleans a result before it is posted |

`MediaClient` and `Status` are imported from `mltgnt.interfaces.media`.

`MediaBridge` passes `TurnResult.post_options` to `MediaClient.post(extra=...)`, both for immediate replies and in `deliver_result`.

`mltgnt.media.slack` (requires the `slack` extra):

| Module | Main names | Purpose |
|--------|------------|---------|
| `config` | `SlackMediaConfig`, `DEFAULT_STATUS_REACTIONS` | See [Media settings](#media-settings) |
| `client` | `SlackClient` | `SlackClient(web_client, config)`. Statuses become reactions. Long text is split at `chunk_max_chars`. A fixed set of `extra` keys is forwarded on post and update (`username`, `icon_emoji`, `icon_url`, `blocks`, `reply_broadcast` on post; `blocks` on update). Any other `extra` key raises `ValueError` before the API call. Also provides `upload(..., *, title=None)`, `react`, and `unreact` |
| `app` | `build_app`, `start_socket_mode` | `build_app(config)` creates a Bolt app. `start_socket_mode(app, config)` blocks in Socket Mode |
| `inbound` | `to_media_event`, `strip_mentions`, `thread_ts_from_event`, `files_to_attachments` | Converts a Slack event to a `MediaEvent` |
| `history` | `extract_text_from_message` | Extracts display text from a Slack message dict |
| `media_store` | `save_images(...) -> SaveImagesResult`, `SavedMedia`, `SkippedMedia`, `SaveImagesResult`, `safe_filename` | Downloads image attachments |
| `mrkdwn` | `markdown_to_mrkdwn` | Converts Markdown to Slack mrkdwn |

`mltgnt.media.webchat` (the app requires the `webchat` extra):

| Module | Main names | Purpose |
|--------|------------|---------|
| `config` | `WebChatMediaConfig`, `WebChatChannel`, `ResolvedWebChatChannel`, `WebPushConfig` | See [Media settings](#media-settings) |
| `pwa` | `manifest`, `service_worker_source`, `resolve_pwa_icon` | PWA manifest (`start_url` is `/`), service worker source, and icon paths |
| `push` | `PushSubscriptionStore`, `PushWorker`, `push_enabled` | Web Push subscription JSONL store and tail worker over all channel stores |
| `client` | `WebChatClient` | `WebChatClient(config, *, store=None, files=None, author="assistant")`. `store_for(space)` returns the per-channel `WebChatStore` (or `None`). `post` / `upload` choose the channel store by `space`; unknown `space` returns `None` / `False`. `upload(path, space, thread)` posts a PNG / JPEG / GIF / WebP image as a message |
| `files` | `WebChatFiles`, `CONTENT_TYPES`, `content_type_for` | Message images under `<files_dir>/<YYYY-MM-DD>/<hex>.<ext>`; the relative path is the file id |
| `store` | `WebChatStore`, `KINDS`, `MESSAGE_KINDS` | `WebChatStore` subclasses `JsonlMessageStore` (the JSONL message store shared with the hub). Daily JSONL of message snapshots. `KINDS = ("message", "update", "status", "bookmark", "reaction")` |
| `app` | `create_app`, `serve`, `EventHandler`, `parse_event_id` | `create_app(config, bridge, *, store=None, files=None, poll_interval_sec=0.5, stream_timeout_sec=None)` serves `GET /` (redirects to the default channel), slug routes `GET /c/{slug}`, `GET /c/{slug}/t/{message_id}` (thread permalink), `GET /c/{slug}/p/{message_id}` (message permalink), `GET /c/{slug}/bookmarks`, `GET /config` (includes `push_enabled`, `channels`, and `default_channel`), `GET /api/channels`, per-channel API under `GET /api/c/{slug}/messages` (`?day=`, or `?limit=` with optional `&before=<ISO ts>`), `POST /api/c/{slug}/messages`, `GET /api/c/{slug}/threads/{thread_id}`, `POST /api/c/{slug}/messages/{message_id}/bookmark`, `GET /api/c/{slug}/bookmarks`, `GET /api/c/{slug}/stream` (SSE), PWA routes (`/manifest.webmanifest`, `/sw.js`, `/pwa/icon-192.png`, `/pwa/icon-512.png`), optional push routes when enabled (`/push/vapid-public-key`, `POST /push/subscriptions`, `DELETE /push/subscriptions`), `GET /assets/{name}`, `POST /files?name=` (raw image body), `GET /files/{day}/{name}`. `PushWorker` tails all channel stores when push is enabled. `serve(app, config)` listens on `config.host:config.port` |
| `inbound` | `to_media_event`, `file_entries`, `DEFAULT_AUTHOR`, `MAX_FILES` | Converts a `POST /api/c/{slug}/messages` body to a `MediaEvent` |
| `ui` | `INDEX_HTML` | Single-page UI served at `GET /`: dark, Slack-like single channel with a thread pane, image attach (button / drag and drop / paste) and a lightbox |


`mltgnt.media.hub` (requires the `hub` extra):

| Module | Main names | Purpose |
|--------|------------|---------|
| `config` | `HubMediaConfig` | Remote hub client settings: `hub_url`, `host_id`, `token_env`, `rooms` (each item is a room name or `{"name": ..., "auto_reply": bool}`, default `True`; `rooms` is normalized to names and the `auto_reply: false` ones are in `no_reply_rooms`), `cursor_dir`, `poll_interval_sec`, `space_prefix`, `guard`, optional `outbound_filter` |
| `guard` | `GuardConfig`, `GuardVerdict`, `check` | Pure hop / rate / agent-run limits before posting (`hop_limit`, `max_agent_run`, `min_interval_sec`, `room_daily_limit`). **`too_fast` applies only within an existing thread**; root posts are not subject to the room-wide interval check. |
| `client` | `HubClient`, `UrllibTransport` | `HubClient(config, *, persona, transport=None, display=None)` is a `MediaClient` over the hub HTTP API; optional `display` sets `HubMessage.display` on outbound posts. `UrllibTransport` implements `HubTransport`. Both expose **`HubClient.last_error`** and **`UrllibTransport.last_error`** (`str | None`) with structured reasons such as **`http:<status>:<reason>`** on HTTP API rejection; transport return types are unchanged. |
| `inbound` | `to_media_event` | Hub poll payload → `MediaEvent` (uses `space_prefix` + room id) |
| `subscriber` | `HubSubscriber` | `DaemonComponent` that polls rooms, persists cursors under `cursor_dir`, and calls `handle_event` |
| `server` | `HubServerConfig`, `load_server_config` | Hub server settings YAML (`load_server_config` raises `ConfigError` with a hint on invalid YAML, a non-UTF-8 file, invalid values or missing tokens; unknown keys raise `ConfigError` with code `HUB_UNKNOWN_KEY` and a hint listing the allowed keys). Run the relay with the CLI `mltgnt hub serve` |

Hub envelopes live in `mltgnt.interfaces.hub` (`HubAddress`, `HubDisplay`, `HubMessage`, `HubTransport`) so core layers never import `mltgnt.media.hub`.

`mltgnt.media.matrix` (stdlib only; no optional extra):

| Module | Main names | Purpose |
|--------|------------|---------|
| `config` | `MatrixMediaConfig` | Homeserver URL, bot `user_id`, `access_token_env` (default `MATRIX_ACCESS_TOKEN`), room key map, `allowed_senders`, `space_prefix`, files and sync settings. Room keys are `[a-z0-9-]+`; `space_id` is `space_prefix` + key (no `:`). |
| `client` | `MatrixClient`, `MatrixTransport`, `UrllibMatrixTransport`, `MatrixResponse` | `MatrixClient(config, *, transport=None)` implements `MediaClient` (post / update / typing / reaction / upload). `remember(event_id, room_id)` registers inbound ids for `set_status` / `react` / `update`. |
| `inbound` | `to_media_event` | Matrix `m.room.message` -> `MediaEvent` (text, image, file; thread roots; quote stripping). Ignores encrypted events, edits, notices, and disallowed senders. |
| `markdown` | `to_html` | Small Markdown subset -> HTML for `formatted_body` (escaped; no raw HTML). |
| `subscriber` | `MatrixSubscriber`, `EventHandler` | Long-poll `GET /_matrix/client/v3/sync`, persist `matrix_sync.json`, deliver events to `MediaBridge`, auto-join invited rooms, one-time notice for encrypted rooms. |

Prepare a Matrix homeserver (for example Conduit), create a bot user and access token, set `MATRIX_ACCESS_TOKEN` (or the name in `access_token_env`), invite the bot to **unencrypted** rooms listed in `rooms`, and list human senders in `allowed_senders`. WebChat and Slack stay unchanged; Matrix is an additional inbound/outbound medium.

### Submodule export index (`__all__` supplement)

Names exported from submodule `__all__` lists that are not repeated in the tables above.

| Name | Kind | Signature / fields | Defined in |
|------|------|--------------------|------------|
| `ack_reply` | | see source | `mltgnt.patrol` |
| `apply_patrol_ask_answer` | | see source | `mltgnt.patrol.asks` |
| `patrol_ask_store` | | see source | `mltgnt.patrol.asks` |
| `patrol_reaction_hook` | | see source | `mltgnt.patrol.asks` |
| `append_turn` | | see source | `mltgnt.conversation.session_store` |
| `configure_llm_factory` | | see source | `mltgnt.conversation.session_compact` |
| `configure_on_set` | | see source | `mltgnt.conversation.thread_persona_store` |
| `latest_session` | | see source | `mltgnt.conversation.session_store` |
| `read_state` | | see source | `mltgnt.conversation.thread_queue` |
| `register_bot_post` | | see source | `mltgnt.conversation.thread_index` |
| `save_images` | | see source | `mltgnt.media.slack.media_store` |
| `SessionRecord` | | see source | `mltgnt.conversation.session_store` |
| `sessions_dir` | | see source | `mltgnt.conversation.session_store` |
| `set_persona` | | see source | `mltgnt.conversation.thread_persona_store` |

## Protocols / Extension Points

| Extension point | Module | Contract | Consumed by |
|-----------------|--------|----------|-------------|
| `MediaClient` | `mltgnt.interfaces.media` | `post` / `update` / `set_status` / `upload` / `react` | `PersonaScheduler`, `MediaBridge`. Implemented by `SlackClient` and `WebChatClient` |
| `TurnHandler` | `mltgnt.interfaces.turn` | `handle(turn: TurnInput) -> TurnResult`. `TurnInput` may carry `author_id` (optional). `TurnResult.kind` is `"reply"` or `"task"`; it also carries `text`, `task_ref`, `reaction`, and `post_options` | `MediaBridge` |
| `HookRegistry` hooks | `mltgnt.media` | `OnInbound(event) -> bool` (`True` stops the turn), `BeforeDispatch(turn) -> TurnInput`, `AfterPost(result, message_id)`, `OnResult(uid, body)` | `MediaBridge` |
| `EventHandler` | `mltgnt.media.webchat.app` | `handle_event(event: MediaEvent)` | `create_app`. `MediaBridge` satisfies it |
| `DaemonComponent` | `mltgnt.daemon` | `name` property, non-blocking `start()`, `stop()` | `mltgnt run` |
| `HubTransport` | `mltgnt.interfaces.hub` | `send`, `poll`, `revise`, `guard_context` for hub HTTP relay | `HubClient`, `UrllibTransport`, `HubSubscriber` |
| `EventHandler` | `mltgnt.media.hub.subscriber` | `handle_event(event: MediaEvent, **kwargs)`; called with `auto_reply=False` for rooms configured with `auto_reply: false` | `HubSubscriber` polls rooms and delivers inbound events |
| `EventHandler` | `mltgnt.media.matrix.subscriber` | `handle_event(event: MediaEvent)` | `MatrixSubscriber` polls `/sync` and delivers inbound events |
| `LLMCaller` | `mltgnt.agent._runner` | `(prompt, *, tool_result=None) -> str \| None` | `run_work_loop(llm_call=...)` |
| `ToolExecutor` | `mltgnt.agent._runner` | `(tool_name, tool_args) -> str`. `MemoryToolExecutor` is a built-in implementation | `run_work_loop(tools=...)` |
| `SkillRunner` | `mltgnt.agent.work_loop` | `(skill_name, arguments, *, parent_correlation_id) -> Outcome`. `GhdagSkillRunner` is the built-in implementation | `run_work_loop(skill_runner=...)` |
| `ActionFn` | `mltgnt.scheduler.models` | `(job: ScheduleJob) -> Outcome` | `PersonaScheduler(actions={name: fn})` |
| `PersonaProtocol` | `mltgnt.interfaces` | Structural persona type. `Persona` satisfies it | Skill runner, routing |
| `LanguagePack` | `mltgnt.config.language` | Frozen dataclass of locale vocabulary | See [LanguagePack](#languagepack) |

## Architecture

### Packages

All packages live under `src/mltgnt/`.

| Package | Role |
|---------|------|
| `agent` | Tool-calling loop, work loop with `run_skill`, dispatch decision, Reflexion, plan tracking |
| `bridges` | ghdag integration: LLM calls, DAG submission and cancel requests, file I/O, VCS commits, audit hooks |
| `cli` | `mltgnt` console entry point (`run`, `memory dream`, `memory migrate`, `skill lint`, `skill explain`, `hub serve`) |
| `config` | Frozen config dataclasses and `LanguagePack` |
| `conversation` | Per-conversation queue, session ledger, thread index, persona bindings |
| `daemon` | `DaemonComponent` contract for long-lived media and scheduler processes (`mltgnt run` supervises them) |
| `interfaces` | Dependency-free DTOs and Protocols (`media`, `turn`, `hub` envelopes) |
| `media` | `MediaBridge` core (`_core`, shared `jsonl_store`) plus `slack`, `webchat`, and `hub` adapters |
| `memory` | Episodic log, semantic store, dream summaries (`dream`), search |
| `persona` | Markdown persona loading, validation, compression, prompt execution |
| `routing` | Space-to-persona resolution, triage helpers, agentic skill discovery |
| `scheduler` | YAML-driven jobs with built-in `noop`, `skill`, `patrol`, optional `memory_dream` and `turn`, plus custom `actions` and state pruning |
| `patrol` | Quiet-hours patrol gate, observation/speak skill pair, post targets, and `ack_reply` state helpers |
| `skill` | Skill discovery, matching, variable substitution, execution |

`exceptions.py` defines `MltgntError`, `ConfigError`, `EngineConfigError`, `ScheduleConfigError`, `MediaConfigError`, `PatrolConfigError`, `NotConfiguredError`, and `DependencyError`. `__main__.py` makes `python -m mltgnt` work.

### Modules

Inventory of every `src/mltgnt/**/*.py` module (roles from module docstrings).

| Module | Responsibility | Depends toward |
|--------|----------------|----------------|
| `mltgnt.__init__` | mltgnt — building blocks for persona agents that live in chat (persona, memory, skills, scheduler and loop, media). | entry |
| `mltgnt.__main__` | Console-script entry: calls `mltgnt.cli.main.main` for `python -m mltgnt`. | entry |
| `mltgnt._llm_reply` | Normalize line-oriented LLM replies for strict token checks. | shared |
| `mltgnt._punctuation` | Unicode-property punctuation predicates shared across packages. | shared |
| `mltgnt.env` | Single owner of process environment reads for src/mltgnt (media still reads directly). | shared |
| `mltgnt._source_markers` | Internal helpers for leading source-origin marker lines in assistant text. | shared |
| `mltgnt.agent.__init__` | mltgnt.agent — generic agent loop + decision-layer skeleton (#3318). | L2 → L3–L5 |
| `mltgnt.agent._parse` | mltgnt.agent._parse — parse JSON from an LLM response. | L2 → L3–L5 |
| `mltgnt.agent._runner` | mltgnt.agent._runner — generic agent loop. | L2 → L3–L5 |
| `mltgnt.agent.deterministic_gate` | Deterministic gate (no side effects, medium-agnostic) (#3318). | L2 → L3–L5 |
| `mltgnt.agent.dispatch_decision` | Dispatch decision skeleton (#3318). | L2 → L3–L5 |
| `mltgnt.agent.dispatch_preflight` | Preflight skeleton before dispatch (#3318). | L2 → L3–L5 |
| `mltgnt.agent.persona_turn` | Standard one-turn persona conversation flow (#7434). | L2 → L3–L5 |
| `mltgnt.agent.plan` | mltgnt.agent.plan — work plan data structure and JSON contract (#3855). | L2 → L3–L5 |
| `mltgnt.agent.reflexion` | mltgnt.agent.reflexion — deterministic default Reflexion evaluator (#3855). | L2 → L3–L5 |
| `mltgnt.agent.work_loop` | mltgnt.agent.work_loop — generic work loop with optional skill delegation. | L2 → L3–L5 |
| `mltgnt.bridges.__init__` | Re-exports the `ghdag_bridge` submodule. | L4 → L5 (+ ghdag) |
| `mltgnt.bridges.audit_adapter` | Maps mltgnt audit records onto ghdag `DagHooks` callbacks. | L4 → L5 (+ ghdag) |
| `mltgnt.bridges.files_adapter` | mltgnt.bridges.files_adapter | L4 → L5 (+ ghdag) |
| `mltgnt.bridges.ghdag_bridge` | mltgnt.bridges.ghdag_bridge — wrapper around TaskQueue + wait_for_result. | L4 → L5 (+ ghdag) |
| `mltgnt.bridges.llm_adapter` | mltgnt.bridges.llm_adapter | L4 → L5 (+ ghdag) |
| `mltgnt.cli.__init__` | CLI package root (`run`, `memory`, `hub` subcommand modules). | entry (CLI) |
| `mltgnt.cli.hub` | mltgnt.cli.hub — hub serve subcommand. | entry (CLI) |
| `mltgnt.cli.main` | Builds the root `argparse` tree and routes to subcommand handlers. | entry (CLI) |
| `mltgnt.cli.memory` | mltgnt.cli.memory — memory dream show/forget and migrate subcommands. | entry (CLI) |
| `mltgnt.cli.skill` | mltgnt.cli.skill — skill lint and explain subcommands. | entry (CLI) |
| `mltgnt.cli.run` | `mltgnt run` implementation: host factory, daemon components, process lifecycle. | entry (CLI) |
| `mltgnt.cli.schedule` | `mltgnt schedule run-once`: run one scheduled job via a host scheduler factory. | entry (CLI) |
| `mltgnt.config.__init__` | mltgnt.config — host-independent configuration dataclasses. | cross-cutting (any layer) |
| `mltgnt.config.language` | mltgnt.config.language — language-pack dataclass for locale-specific vocabulary. | cross-cutting (any layer) |
| `mltgnt.conversation.__init__` | mltgnt.conversation — media-agnostic conversation layer (#3317). | L3 → L4–L5 |
| `mltgnt.conversation.session_compact` | Automatic compaction of conversation logs (#3317). | L3 → L4–L5 |
| `mltgnt.conversation.session_store` | Conversation-layer session ledger and turn log (#3317). | L3 → L4–L5 |
| `mltgnt.conversation.thread_index` | Conversation-layer thread index (#3317). | L3 → L4–L5 |
| `mltgnt.conversation.thread_persona_store` | JSONL persistence for conversation-bound personas (#3317). | L3 → L4–L5 |
| `mltgnt.conversation.thread_queue` | Conversation-layer wait queue (#3317). | L3 → L4–L5 |
| `mltgnt.daemon.__init__` | Re-exports `DaemonComponent`. | L1 → L2–L5 |
| `mltgnt.daemon._pidlock` | PID file lock used internally by `DaemonRunner`: an exclusive `fcntl.flock` on the PID file, released by the OS when the process exits (including a crash or `SIGKILL`). The PID written into the file is informational only. Without `fcntl` (Windows) it falls back to checking whether the recorded PID is alive. | L1 → L2–L5 |
| `mltgnt.daemon._runner` | Supervises registered `DaemonComponent`s with restart/backoff on exit. | L1 → L2–L5 |
| `mltgnt.exceptions` | mltgnt.exceptions — shared exception type hierarchy. | shared |
| `mltgnt.interfaces.__init__` | Re-exports `PersonaProtocol`. | L5 (no inward deps) |
| `mltgnt.interfaces.hub` | Hub envelope types and transport boundary (no media-layer imports). | L5 (no inward deps) |
| `mltgnt.interfaces.id_map` | Opaque conversation id <-> (space, thread) mapping. | L5 (no inward deps) |
| `mltgnt.interfaces.media` | Media-agnostic client contract (MediaClient / Status) and the legacy adapter. | L5 (no inward deps) |
| `mltgnt.interfaces.persona` | Persona-related DTOs shared across layers (no upward imports). | L5 (no inward deps) |
| `mltgnt.interfaces.turn` | Conversation-layer boundary types (neck: TurnInput / TurnResult) and TurnHandler Protocol. | L5 (no inward deps) |
| `mltgnt.interfaces.types` | L1 DTO — type definitions for the interfaces layer. | L5 (no inward deps) |
| `mltgnt.media.__init__` | Media layer (Slack / WebChat implementations live in submodules). | L1 → L2–L5 |
| `mltgnt.media._core.__init__` | Media-agnostic core shared by media implementations. | L1 → L2–L5 |
| `mltgnt.media._core.bridge` | Media-agnostic flow of one turn: MediaEvent -> admit -> TurnHandler -> post -> finalize. | L1 → L2–L5 |
| `mltgnt.media._core.cancel` | Cancel a conversation's jobs from the thread. | L1 → L2–L5 |
| `mltgnt.media._core.component` | Supervise a media bridge: run it, report each exit, restart with backoff. | L1 → L2–L5 |
| `mltgnt.media._core.config` | Settings shared by media implementations. Implementations subclass MediaConfig. | L1 → L2–L5 |
| `mltgnt.media._core.hooks` | Host hook points around one media turn. | L1 → L2–L5 |
| `mltgnt.media._core.jsonl_store` | Append-only JSONL message store (one file per day). Shared by webchat and hub. | L1 → L2–L5 |
| `mltgnt.media._core.pending` | Pending-request metadata store (one JSON file per request id). | L1 → L2–L5 |
| `mltgnt.media._core.sanitizer` | Pure helpers that strip internal markers from an agent result before posting. | L1 → L2–L5 |
| `mltgnt.media._core.thread_reactions` | Reaction layer of the conversation wait queue: admit result -> message status. | L1 → L2–L5 |
| `mltgnt.media._core.types` | Media-agnostic inbound / outbound message types. | L1 → L2–L5 |
| `mltgnt.media.hub.__init__` | Hub medium: multi-host JSONL message relay (no slack/webchat imports). | L1 → L2–L5 |
| `mltgnt.media.hub.client` | HubClient (MediaClient) and urllib-based HubTransport. | L1 → L2–L5 |
| `mltgnt.media.hub.config` | Hub media client / subscriber settings (stdlib only; no FastAPI import). | L1 → L2–L5 |
| `mltgnt.media.hub.guard` | Pure guard checks for hub message posting (no I/O). | L1 → L2–L5 |
| `mltgnt.media.hub.inbound` | Hub envelope rows -> MediaEvent (no FastAPI). | L1 → L2–L5 |
| `mltgnt.media.hub.server` | FastAPI hub server: per-room JSONL stores and bearer auth. | L1 → L2–L5 |
| `mltgnt.media.hub.subscriber` | Poll hub rooms and deliver inbound messages to a host handler. | L1 → L2–L5 |
| `mltgnt.media.matrix.__init__` | Matrix media implementation (Matrix client medium; stdlib and mltgnt only). | L1 → L2–L5 |
| `mltgnt.media.matrix.client` | Matrix MediaClient and urllib transport. | L1 → L2–L5 |
| `mltgnt.media.matrix.config` | Matrix-specific media settings. | L1 → L2–L5 |
| `mltgnt.media.matrix.inbound` | Matrix client event dict -> MediaEvent. | L1 → L2–L5 |
| `mltgnt.media.matrix.markdown` | Markdown to a small HTML subset for Matrix formatted_body. | L1 → L2–L5 |
| `mltgnt.media.matrix.subscriber` | Poll Matrix /sync and deliver inbound messages. | L1 → L2–L5 |
| `mltgnt.media.slack.__init__` | Slack media implementation. Import from the submodules (requires the ``slack`` extra at runtime). | L1 → L2–L5 |
| `mltgnt.media.slack.app` | Slack Bolt App factory and Socket Mode start-up. Bolt is imported lazily. | L1 → L2–L5 |
| `mltgnt.media.slack.client` | SlackClient: MediaClient implementation over a Slack WebClient. | L1 → L2–L5 |
| `mltgnt.media.slack.config` | Slack-specific media settings. | L1 → L2–L5 |
| `mltgnt.media.slack.history` | Text extraction from Slack messages (blocks / attachments / tables) and thread fetch. | L1 → L2–L5 |
| `mltgnt.media.slack.inbound` | Slack event dict -> MediaEvent. | L1 → L2–L5 |
| `mltgnt.media.slack.media_store` | Download image files attached to a Slack event and store them locally. | L1 → L2–L5 |
| `mltgnt.media.slack.mrkdwn` | Markdown -> Slack mrkdwn conversion. | L1 → L2–L5 |
| `mltgnt.media.webchat.__init__` | WebChat media implementation. Import from the submodules (the app requires the ``webchat`` extra). | L1 → L2–L5 |
| `mltgnt.media.webchat.app` | FastAPI app of the WebChat medium. FastAPI / uvicorn are imported lazily. | L1 → L2–L5 |
| `mltgnt.media.webchat.client` | WebChatClient: MediaClient implementation over the WebChat store. | L1 → L2–L5 |
| `mltgnt.media.webchat.config` | WebChat-specific media settings. | L1 → L2–L5 |
| `mltgnt.media.webchat.files` | Image files attached to WebChat messages. | L1 → L2–L5 |
| `mltgnt.media.webchat.inbound` | WebChat ``POST /messages`` body -> MediaEvent. | L1 → L2–L5 |
| `mltgnt.media.webchat.push` | Web Push subscription store, validation, and tail worker for WebChat. | L1 → L2–L5 |
| `mltgnt.media.webchat.pwa` | PWA manifest, service worker source, and icon resolution for WebChat. | L1 → L2–L5 |
| `mltgnt.media.webchat.store` | Append-only message store: one ``YYYY-MM-DD.jsonl`` file per day, one JSON row per line. | L1 → L2–L5 |
| `mltgnt.media.webchat.ui` | Static single-page UI of the WebChat medium (served by ``GET /``). | L1 → L2–L5 |
| `mltgnt.memory.__init__` | mltgnt.memory — re-export hub. | L3 → L4–L5 |
| `mltgnt.memory._chroma` | Semantic search backend using a Chroma vector DB. | L3 → L4–L5 |
| `mltgnt.memory._commit` | mltgnt.memory._commit — debounced git commits of memory files. | L3 → L4–L5 |
| `mltgnt.memory._format` | mltgnt.memory._format — parse and format memory files. | L3 → L4–L5 |
| `mltgnt.memory._iterative` | mltgnt.memory._iterative — iterative retrieval using judge_sufficiency. | L3 → L4–L5 |
| `mltgnt.memory._scoring` | Scoring via cosine similarity. | L3 → L4–L5 |
| `mltgnt.memory._sufficiency` | mltgnt.memory._sufficiency — LLM-based sufficiency judgment. | L3 → L4–L5 |
| `mltgnt.memory._tfidf` | TF-IDF-based text vectorization. | L3 → L4–L5 |
| `mltgnt.memory.api` | mltgnt.memory.api — path resolve, lock, append, read (CRUD). | L3 → L4–L5 |
| `mltgnt.memory.archive` | mltgnt.memory.archive — move old episodes to monthly archive files. | L3 → L4–L5 |
| `mltgnt.memory.context` | mltgnt.memory.context — deterministic memory context assembly. | L3 → L4–L5 |
| `mltgnt.memory.core_render` | mltgnt.memory.core_render — render the always-loaded memory core. | L3 → L4–L5 |
| `mltgnt.memory.dream.__init__` | mltgnt.memory.dream — dream.json synthesis API. | L3 → L4–L5 |
| `mltgnt.memory.dream._format` | mltgnt.memory.dream._format — DreamSection / DreamSummary and JSON conversion. | L3 → L4–L5 |
| `mltgnt.memory.dream.api` | mltgnt.memory.dream.api — read/write dream.json. | L3 → L4–L5 |
| `mltgnt.memory.dream.selector` | mltgnt.memory.dream.selector — select personas for synthesis. | L3 → L4–L5 |
| `mltgnt.memory.dream.synthesizer` | mltgnt.memory.dream.synthesizer — synthesize DreamSummary via LLM. | L3 → L4–L5 |
| `mltgnt.memory.episodes` | mltgnt.memory.episodes — append user/assistant turn pairs to episodic memory. | L3 → L4–L5 |
| `mltgnt.memory.reflect_job` | mltgnt.memory.reflect_job — deterministic collect / validate / apply steps of the reflection job. | L3 → L4–L5 |
| `mltgnt.memory.reflection` | mltgnt.memory.reflection — reflection prompt, parser and applier. | L3 → L4–L5 |
| `mltgnt.memory.search` | mltgnt.memory.search — relevance search, sufficiency, iterative retrieval. | L3 → L4–L5 |
| `mltgnt.memory.scoring` | mltgnt.memory.scoring — public access to `score_entries` / `ScoredEntry` (loads numpy). | L3 → L4–L5 |
| `mltgnt.memory.semantic` | mltgnt.memory.semantic — semantic memory store (``semantic.jsonl``). | L3 → L4–L5 |
| `mltgnt.memory.tools` | mltgnt.memory.tools — ``remember`` / ``recall`` / ``forget`` tool executor. | L3 → L4–L5 |
| `mltgnt.persona.__init__` | mltgnt.persona — persona management module | L3 → L4–L5 |
| `mltgnt.persona.extractor` | mltgnt.persona.extractor — H2 section parse and light/heavy text extract (#3318). | L3 → L4–L5 |
| `mltgnt.persona.formatter` | mltgnt.persona.formatter — tone formatting and persona prefixes (#3318). | L3 → L4–L5 |
| `mltgnt.persona.frontmatter` | mltgnt.persona.frontmatter | L3 → L4–L5 |
| `mltgnt.persona.loader` | mltgnt.persona.loader | L3 → L4–L5 |
| `mltgnt.persona.phrases` | mltgnt.persona.phrases — read ops.phrases (#3318). | L3 → L4–L5 |
| `mltgnt.persona.registry` | mltgnt.persona.registry | L3 → L4–L5 |
| `mltgnt.persona.resolve` | mltgnt.persona.resolve — choose responder and PersonaContext (#3318). | L3 → L4–L5 |
| `mltgnt.persona.runner` | mltgnt.persona.runner | L3 → L4–L5 |
| `mltgnt.persona.schema` | mltgnt.persona.schema | L3 → L4–L5 |
| `mltgnt.persona.types` | mltgnt.persona.types — persona-layer boundary data (#3318). | L3 → L4–L5 |
| `mltgnt.routing.__init__` | mltgnt.routing — space → persona routing (media-agnostic). | L2 → L3–L5 |
| `mltgnt.routing.agentic_discover` | mltgnt.routing.agentic_discover — skill discovery via AgenticSkillDiscoverer. | L2 → L3–L5 |
| `mltgnt.routing.channel_router` | Resolves a channel or space id to a persona via routing tables. | L2 → L3–L5 |
| `mltgnt.routing.triage` | mltgnt.routing.triage | L2 → L3–L5 |
| `mltgnt.scheduler.__init__` | mltgnt.scheduler — job dispatch core + YAML parser. | L2 → L3–L5 |
| `mltgnt.scheduler.actions.__init__` | Built-in scheduler actions: `noop`, `skill`, `patrol`, optional `memory_dream` and `turn`. | L2 → L3–L5 |
| `mltgnt.scheduler.actions.patrol` | Patrol observe/decide/speak/post action. | L2 → L3–L5 |
| `mltgnt.patrol.__init__` | Host helper `ack_reply` for patrol post acknowledgements. | L2 → L3–L5 |
| `mltgnt.patrol.contract` | Patrol speak reply parsing (`Reply`, `Violation`, `parse_reply`). | L2 → L3–L5 |
| `mltgnt.patrol.rules` | Pure patrol gate rules (`QuietConfig`, `Observation`, `decide`). | L2 → L3–L5 |
| `mltgnt.patrol.asks` | Patrol stamp asks (`patrol_ask_store`, `apply_patrol_ask_answer`, `patrol_reaction_hook` for `HookRegistry.on_reaction`). | L2 → L3–L5 |
| `mltgnt.patrol.state` | Per-job patrol post and ack state under `<state_dir>/patrol/<job_id>/`. | L2 → L3–L5 |
| `mltgnt.skill.requires` | SKILL.md `requires` frontmatter parsing and `missing_requires` checks. | L3 → L4–L5 |
| `mltgnt.scheduler.actions.dream` | mltgnt.scheduler.actions.dream — memory_dream schedule action. | L2 → L3–L5 |
| `mltgnt.scheduler.actions.skill` | Runs a scheduled skill step; optional fan-out uses ghdag reply blocks. | L2 → L3–L5 |
| `mltgnt.scheduler.actions.turn` | `turn` schedule action: runs a `TurnHandler` for a scheduled job. | L2 → L3–L5 |
| `mltgnt.scheduler.base_runner` | mltgnt.scheduler.base_runner — shared ABC for the tick loop. | L2 → L3–L5 |
| `mltgnt.scheduler.fanout` | `fanout_prompt_suffix`: prompt appendix for ghdag `children` reply blocks. | L2 → L3–L5 |
| `mltgnt.scheduler.loader` | Parses scheduler YAML into validated job definitions. | L2 → L3–L5 |
| `mltgnt.scheduler.models` | Scheduler job, schedule, and action dataclasses. | L2 → L3–L5 |
| `mltgnt.scheduler.runner` | Tick loop: fire due jobs and invoke registered actions. | L2 → L3–L5 |
| `mltgnt.scheduler.state` | Persisted run ledger, pruning, and idempotency keys. | L2 → L3–L5 |
| `mltgnt.skill.__init__` | mltgnt.skill — load and run Markdown-based skill files. | L3 → L4–L5 |
| `mltgnt.skill.context` | mltgnt.skill.context — build extra_context from knowledge + memory. | L3 → L4–L5 |
| `mltgnt.skill.lint` | mltgnt.skill.lint — structural validation of SKILL.md frontmatter (V1–V16). | L3 → L4–L5 |
| `mltgnt.skill.outcome` | Structured `Outcome` for skill and scheduler boundaries. | L3 → L4–L5 |
| `mltgnt.skill.signals` | Split skill output into body, status lines, and declarations. | L3 → L4–L5 |
| `mltgnt.skill.loader` | mltgnt.skill.loader — glob SKILL.md and parse frontmatter. | L3 → L4–L5 |
| `mltgnt.skill.declarations` | mltgnt.skill.declarations — SKILL.md declaration lines: split, check, and run. | L3 → L4–L5 |
| `mltgnt.skill.matcher` | mltgnt.skill.matcher — skill matching (slash / literal / triggers / LLM). | L3 → L4–L5 |
| `mltgnt.skill.models` | mltgnt.skill.models — SkillMeta / SkillFile dataclass definitions. | L3 → L4–L5 |
| `mltgnt.skill.runner` | mltgnt.skill.runner — variable substitution and prompt composition. | L3 → L4–L5 |


## Configuration

Environment variables and config dataclass fields are taken from `os.getenv` / `os.environ` usage and public frozen dataclasses in the source tree. mltgnt hardcodes no host paths. Every directory comes from a config object or a function argument.

### Environment variables

| Variable | Read by | Default | Effect |
|----------|---------|---------|--------|
| names in `get_skill_config().passthrough_env` | `mltgnt.skill.runner` | empty | Replaces `$KEY` in skill bodies. Declare at startup with `from mltgnt.config import SkillConfig, set_skill_config` and `set_skill_config(SkillConfig(passthrough_env=("NOTES_ROOT", ...)))`. Undeclared `$KEY` stay as is. Built-in keys win over passthrough |
| `SKILL_IO_TYPECHECK` | `mltgnt.bridges.ghdag_bridge.run_dag` | enabled | `0` turns off the skill I/O type check between DAG steps |
| `MLTGNT_DEFAULT_ENGINE` | `mltgnt.persona.schema.system_default_engine` | `claude` | Engine used when neither the persona nor the caller names one. Read on every call. Must be `claude`, `codex`, or `cursor`; any other value raises `EngineConfigError` (code `DEFAULT_ENGINE_INVALID`, also a `ValueError`) |
| `SLACK_BOT_TOKEN` | `mltgnt.media.slack.app.build_app` | - | Slack bot token. The variable name comes from `SlackMediaConfig.bot_token_env`. If unset, `RuntimeError` is raised |
| `SLACK_APP_TOKEN` | `mltgnt.media.slack.app.start_socket_mode` | - | Slack app-level token. The variable name comes from `SlackMediaConfig.app_token_env`. If unset, `RuntimeError` is raised |

Whether memory files are committed is determined by ghdag's git sink configuration, not by environment variables. Put the configuration in `.ghdag/vcs.yml` in the process's current working directory (or point `.ghdag/config.yml`'s `vcs` key at another file). ghdag does not search parent directories. If that file is missing, the sink does nothing (`get_sink` returns a `NullSink`). If the file exists but does not define `sinks.memory`, ghdag raises `ConfigError` (`VCS_CONFIG_INVALID`); mltgnt logs that as a warning and does not fail memory writes, so no commit is made. If you still use the old names: setting `GHDAG_VCS_CONFIG` stops any ghdag command with `ENV_MOVED`, and `ENABLE_GIT` is not read (setting it has no effect). See [ghdag project settings](https://github.com/sumipan/ghdag#project-settings-ghdag) and [VCS sink config (`vcs.yml`)](https://github.com/sumipan/ghdag#vcs-sink-config-vcsyml) for details.

Memory appends and `dream.json` / `global.json` writes schedule a commit on the ghdag `memory` sink. Commits are debounced per path by `MemoryConfig.commit_debounce_sec` (`<= 0` commits immediately). Commit failures are logged and never raised. `mltgnt.memory.flush_memory_commits()` commits pending paths right away, and it also runs at process exit.

### Config dataclasses (`mltgnt.config`)

All of them are frozen dataclasses.

| Class | Required fields | Optional fields (default) |
|-------|-----------------|---------------------------|
| `PersonaConfig` | - | `weight_map` (copy of `DEFAULT_WEIGHT_MAP`), `section_aliases` (copy of `get_language_pack().persona_section_aliases` when the config is built; empty with `EN`), `exclude_stems` (`frozenset()`) |
| `MemoryConfig` | `chat_dir` | `chat_memory_dir` (`None`), `inject_max_bytes` (`10240`), `inject_max_entries` (`12`), `preferences_max_bytes` (`5120`), `lock_timeout_sec` (`30.0`), `lock_stale_threshold_sec` (`300.0`), `raw_days` (`7`), `mid_weeks` (`3`), `compact_threshold_bytes` (`40960`), `compact_target_bytes` (`25600`), `preferences_section_name`, `protected_layers` (`("caveat",)`), `dream_model` (`""`), `dream_engine` (`"claude"`), `use_dream_summary` (`False`), `dream_dir_name` (`"memory"`), `commit_debounce_sec` (`300.0`), `global_dream_exclude_personas` (`()`) |
| `SchedulerConfig` | `schedule_yaml`, `state_dir`, `timezone` | `salt` (`""`) |
| `SkillConfig` | - | `passthrough_env` (`()`). Part of `mltgnt.config.__all__` with `set_skill_config`; read with `get_skill_config()` (also importable from `mltgnt.config`) |
| `NotesCommitConfig` | - | `subject_prefix` (`"notes"`), `pre_commit` (`()`). Enable with `set_notes_commit_config(...)`; read with `get_notes_commit_config()`. See [Notes commit](#notes-commit) |
| `ConversationConfig` | `queue_dir`, `sessions_dir`, `ledger_dir`, `thread_index_dir`, `thread_persona_path` | `posts_dir` (`None`), `audit_path` (`None`), `stale_after_sec` (`3600`), `max_queued` (`20`), `cleanup_ttl_days` (`14`), `thread_persona_ttl_days` (`30`) |

`DEFAULT_WEIGHT_MAP` maps `Background`, `Values`, `Reaction patterns`, and `Tone` to `heavy`, `Output format` to `reference`, and `Light` to `light`. Its `get` also resolves alias keys through the current `LanguagePack.persona_section_aliases`.

`dream_engine` and `dream_model` choose the LLM for the `memory_dream` action. An empty model means the engine default; for `claude` that is `claude-haiku-4-5-20251001`. The `memory_dream` action is registered only when `use_dream_summary` is true.

### Notes commit

Notes commits are off by default. They run only when the process calls both `set_host_roots(HostRoots(notes=..., host=...))` and `set_notes_commit_config(NotesCommitConfig(...))` once at startup. Call `set_notes_commit_config(None)` to turn them off again.

`HostRoots` requires `notes` and `host` to be existing directories that are not the same path and do not contain one another (otherwise `ConfigError`). `set_host_roots` may run only once per process; calling it again with the same value is a no-op, and a different value raises `ConfigError`.

Two call sites share the same commit machinery:

- **Conversation turns** (`PersonaTurnHandler.handle`): snapshot `git status` on the notes tree before and after the turn, then commit only paths that became dirty during the turn. Paths under the persona memory directory inside the notes tree are excluded (ghdag's `memory` sink commits those). Subject: `<subject_prefix>: turn <persona> <first 12 chars of conversation id> (<n> files)`.
- **Scheduled skills with declared writes** (`run_skill`): runs when `side_effects.writes` includes a line starting with `${NOTES_ROOT}/`. After the skill finishes (success, skipped, or error), commit changed paths that match those lines: strip the `${NOTES_ROOT}/` prefix and use `fnmatch` against each declaration, or treat a trailing `/` as a directory prefix. Subject: `<subject_prefix>: skill <skill> job <job id> (<n> files)`.

If nothing changed, no commit is made.

Declaration matching uses `fnmatch`, so a literal date segment such as `${NOTES_ROOT}/diary/YYYY-MM-DD.md` will not match real files. Use globs instead, for example `${NOTES_ROOT}/diary/*.md`.

Commits use `git add -A -- <paths>` followed by `git commit --only -- <paths>` so unrelated staged files are not included. The commit body lists each path on its own line. On `index.lock` failures, the operation retries up to two times after a one-second pause.

mltgnt does not `push`, `fetch`, `pull`, or `rebase`; the host synchronizes the notes repository.

`pre_commit` holds argv tuples run before each commit. Each command is invoked as `[*argv, *paths]` with working directory set to the host root and `MLTGNT_NOTES_ROOT=<notes root>` added to the environment. Commands time out after 60 seconds. Exit codes do not block the commit; only trailing stdout/stderr is logged. If a hook restores a file to its pre-turn state, that path is omitted from the commit (for example a guard that reverts writes to forbidden locations).

All failures are logged as warnings; turns and jobs are not aborted. If the notes root is not a git repository, notes commits are skipped.

Invalid settings raise `ConfigError` with code `NOTES_COMMIT_CONFIG_INVALID`: blank `subject_prefix`, a `pre_commit` entry that is a bare string, or an empty argv tuple.

Example:

```python
from mltgnt.config import HostRoots, NotesCommitConfig, set_host_roots, set_notes_commit_config

set_host_roots(HostRoots(notes=..., host=...))
set_notes_commit_config(
    NotesCommitConfig(
        subject_prefix="notes",
        pre_commit=(("python3", "-m", "my_guard"),),
    ),
)
```

### Media settings

`MediaConfig` (import from `mltgnt.media`) is a frozen dataclass that each medium subclasses.

| Field | Default | Meaning |
|-------|---------|---------|
| `state_dir` | required | Medium state directory |
| `pending_dir` | required | Pending records for delegated tasks |
| `events_dir` | required | Not read by mltgnt (hosts may still set it when constructing `MediaConfig`) |
| `language` | `get_language_pack()` when the config is built | `LanguagePack` for words, labels, and messages |
| `progress_min_interval_sec` | `5.0` | Not read by mltgnt |

| Subclass | Extra fields (default) |
|----------|------------------------|
| `SlackMediaConfig` | `bot_token_env` (`"SLACK_BOT_TOKEN"`), `app_token_env` (`"SLACK_APP_TOKEN"`), `status_reactions` (`DEFAULT_STATUS_REACTIONS`), `chunk_max_chars` (`3000`, must be positive) |
| `WebChatMediaConfig` | `store_dir` (required, keyword-only), `host` (`"127.0.0.1"`), `port` (`8765`), `space_id` (`"webchat"`), `assets_dir` (`None`), `avatars` (`{}`; author -> file under `assets_dir` or an `http(s)://` URL), `display_names` (`{}`; author -> name. The browser user posts as `"user"`), `channel_name` (`"general"`), `channel_slug` (`"general"`; URL segment under `/c/<slug>/`), `files_dir` (`None` = `<store_dir>/../files`), `max_upload_bytes` (20 MiB), `push` (`WebPushConfig`; VAPID keys and `enabled` flag), `pwa_icon_192` / `pwa_icon_512` (optional basename under `assets_dir` for PWA icons), `header_meters_url` (`None`; when set, a same-origin absolute path such as `/meters.json` that the UI fetches with `cache: no-store`), `channels` (`()`; tuple of `WebChatChannel`. Additional channel `space_id` is `<space_id>.<slug>`; default `store_dir` is `<store_dir>/../channels/<slug>`) |
| `WebPushConfig` | `enabled` (`False`), `vapid_public_key` / `vapid_private_key` (`None`), `vapid_subject` (`mailto:admin@example.invalid`), `body_text` (fixed notification body; message text is never sent). Requires `pip install mltgnt[webchat-push]` and a valid subject (`mailto:` or `https://`) for `push_enabled` |
| `HubMediaConfig` | `hub_url`, `host_id`, `token_env`, `rooms` (required, keyword-only; each item a name or `{"name": ..., "auto_reply": bool}`, `auto_reply` defaults to `True`; derived `no_reply_rooms`), `cursor_dir` (`None`), `poll_interval_sec` (`2.0`), `space_prefix` (`"hub."`), `guard` (`GuardConfig()`), `outbound_filter` (`None`) |
| `MatrixMediaConfig` | `homeserver_url`, `user_id` (required, keyword-only), `access_token_env` (`"MATRIX_ACCESS_TOKEN"`), `rooms` (`{}`), `allowed_senders` (`()`), `space_prefix` (`"matrix."`), `files_dir` (`None` = `<state_dir>/files`), `max_upload_bytes` (20 MiB), `poll_timeout_ms` (`30000`), `encrypted_room_notice` (fixed English notice), `display_names` / `avatars` (`{}`) |

#### WebChat header meters

When `header_meters_url` is set (for example `/meters.json`), the single-page UI loads that path on the same origin with `fetch(..., { cache: "no-store" })`. The host serves JSON shaped like:

```json
{
  "fetched_at": "2026-11-05T12:21:00+09:00",
  "groups": [
    {
      "name": "Example",
      "meters": [
        {"name": "weekly", "used": 0.41, "resets_at": "2026-11-08T04:00:00+09:00", "window_seconds": 604800}
      ]
    }
  ],
  "badges": [
    {"text": "AC 71%", "title": "battery"}
  ]
}
```

Optional `badges` is a list of short status texts the host chooses (each needs a non-empty string `text`; optional `title` becomes the tooltip). They render compactly at the right end of the header, next to the search icon; entries without `text` are skipped. Each meter requires a string `name` and finite `used` (clamped to 0–1 for display). Optional `resets_at` (ISO 8601) and positive `window_seconds` together enable a progress marker and footer text. Invalid JSON, HTTP errors, or malformed payloads hide the header meter region (`console.warn` once); chat and SSE continue unchanged. When `header_meters_url` is unset, `GET /config` returns `"header_meters_url": null` and the UI does not fetch meter data.

### LanguagePack

`mltgnt.config.language.LanguagePack` is a frozen dataclass that holds locale vocabulary. `EN` is the only pack that ships with mltgnt, and it is the default. Functions that take `pack=None`, and configs that leave out `language`, use the current pack from `get_language_pack()`.

To use another locale, define your own `LanguagePack` and call `set_language_pack(pack)` once at startup, before you build any `MediaConfig` or `PersonaConfig`. Passing anything other than a `LanguagePack` raises `TypeError`.

| Group | Fields | Used by |
|-------|--------|---------|
| Request gates | `work_request_markers`, `create_request_markers`, `deferred_patterns` | `mltgnt.agent.deterministic_gate` |
| Persona text | `compress_prompt_template`, `v21_required_sections`, `v21_example_section`, `meta_header_needles`, `dedupe_opener_re`, `persona_cut_re`, `persona_end_re`, `exclude_stems` | `mltgnt.persona`, persona listing |
| Persona headings | `persona_section_aliases` (default `{}`) | Maps localized legacy headings to canonical English names. Used by the persona loader, section validation, light/heavy extraction, `extract_triage_section`, `DEFAULT_WEIGHT_MAP`, and the `PersonaConfig.section_aliases` default |
| Conversation | `cancel_words`, `composite_header`, `composite_cancel_suffix` | `mltgnt.conversation.thread_queue`, `mltgnt.config.language.is_cancel_request` (re-exported as `mltgnt.media.is_cancel_request`) |
| Media | `approval_words` | `approval_words` is read by patrol approval replies via `mltgnt.config.language.is_approval` |
| Memory tools | `memory_core_heading`, `memory_thread_tail_heading`, `memory_recent_heading` | `mltgnt.memory.context` |
| Accepted but not read by mltgnt | `remember_trigger_words`, `forget_trigger_words`, `phase1_meta_prefixes`, `phase1_meta_markers`, `status_labels`, `enqueue_failed_text`, `progress_line_pattern` | Still on `LanguagePack` for host compatibility; mltgnt does not read these fields |

The first ten fields (request gates, persona text up to `persona_cut_re`, and `exclude_stems`) are required. All other fields have English defaults or empty defaults.

### Scheduler jobs

`PersonaScheduler` loads jobs from `yaml_path` or `SchedulerConfig.schedule_yaml`, or from the `jobs=` argument when you do not want a YAML file. Construction raises `ConfigError` when no state directory and no schedule source are provided (there is no default directory or file name). A YAML error raises `ConfigError`. `load_schedule_jobs` and `ScheduleJob.from_dict` raise `ScheduleConfigError` (a `ConfigError` and `ValueError`): code `SCHEDULE_UNKNOWN_KEY` for unknown top-level or job keys (the message includes `unknown keys` and close-match hints, and the hint lists the allowed keys), and `SCHEDULE_INVALID` for broken YAML, wrong types, missing required job keys, and every other invalid value (**Unreleased**). `mltgnt schema show schedule` prints the JSON Schema with the allowed keys; combination rules stay in the loader.

If an action raises an exception, the job is marked failed with `<ExceptionType>: <message>`, a failure notice is posted, and the result is recorded to memory. Once per calendar day the scheduler prunes state files older than `state_keep_days` (default `30`).

Built-in actions return `Outcome`. For jobs that write daily state (`mode` other than `interval`, and not `chain_every_run`):

| Outcome | Daily state | Post | Memory | `depends_on` downstream | `chain_every_run` downstream |
|---------|-------------|------|--------|---------------------------|------------------------------|
| `ok` | done | body when non-empty | recorded | runs | passes body as `upstream_output` |
| `skipped` | skipped | no | not recorded | marked skipped | not fired |
| `failed` | failed (reason: first 400 chars of `detail`) | `code` and last 400 chars of `detail` | recorded | marked failed (`on_chain_failure` controls notify) | not fired |

`mode: interval` and `chain_every_run` jobs skip daily state marks. They post only when `notify` is not `silent`. Memory recording additionally requires `memory: true`, a `persona`, and for `ok` outcomes a non-empty body.

When a skill's `requires` are not met, the scheduler skips without calling `run_skill` and posts the skip reason (unlike `Outcome.skipped` from skill output). Custom `actions` must return `Outcome`; any other return becomes `failed("CONTRACT_VIOLATION")`. On `ok`, run-less declarations are passed to `declaration_receivers` before state is written; receiver exceptions become `DECLARATION_FAILED` and stop downstream chains. Missing receivers for run-less declarations make `start_background` raise `DeclarationError`. `run_skill` may also return `USAGE_ERROR`, `CONTRACT_VIOLATION`, `DECLARATION_FAILED`, and `PIPELINE_FAILED`.

| Field | Default | Notes |
|-------|---------|-------|
| `id`, `mode`, `action` | required | `mode` is `scheduled` (needs `every_day_at`), `interval` (needs `interval_minutes > 0`), `fuzzy_window` (needs `window_start` and `window_end`; windows that cross midnight are rejected), or `chained` (runs once every `depends_on` job is done) |
| `notify` | `silent` | `silent` or `post`. `post` sends the result to the job's notify channel (`space`, else the scheduler's channel resolution) |
| `timezone` | scheduler time zone | IANA name; an unknown name raises `ScheduleConfigError` |
| `enabled` | `true` | |
| `action_args` | `{}` | Must be a mapping. See below |
| `every_day_at`, `window_start`, `window_end` | `null` | `HH:MM` |
| `every_week_on` | `null` | `monday` to `sunday` |
| `interval_minutes` | `null` | |
| `fuzzy_method` | `hash` | `hash` or `random` |
| `on_window_missed` | `notify` | `notify`, `silent`, or `mark_done` |
| `persona` | `null` | |
| `space` | `null` | Channel to post to. Needs `notify: post` |
| `timeout_seconds` | `600` | Wait timeout. `action_args.timeout_seconds` takes precedence |
| `memory` | `false` | |
| `depends_on` | `[]` | Upstream job ids |
| `on_chain_failure` | `abort_notify` | |
| `chain_every_run` | `false` | Needs `mode: chained` and `depends_on`. Fires after every successful upstream run and passes the upstream output on as `upstream_output`. If the job is still running, the new upstream output is dropped with a warning |

`action_args` of the built-in `skill` action:

| Key | Default | Effect |
|-----|---------|--------|
| `skill`, `persona` | required | Skill name and persona name |
| `argv` | `[]` | Arguments joined into `$ARGUMENTS`. For LLM skills whose body has no `$ARGUMENTS` and no `$0`, `$1`, ... placeholder, the joined arguments are appended to the prompt in an `## Arguments` section, before the upstream output section. `upstream_output` from chained jobs is appended for LLM skills; for script-only skills (`SkillMeta.run`), upstream bytes are written under `jobs/upstream/` and the path is passed in the `MLTGNT_UPSTREAM_FILE` environment variable (**Unreleased**) prepended to the shell command |
| `engine`, `model` | persona frontmatter | LLM engine and model |
| `permission` | `null` | Passed to ghdag |
| `task_timeout_sec` | `null` | Positive number of seconds, sent to ghdag as the task execution limit. Invalid values are ignored with a warning |
| `knowledge_count`, `memory_max_bytes`, `memory_exclude_source_tags` | `0`, `0`, `null` | Opt-in context from skill knowledge files and persona memory |
| `enable_pipeline` | `false` | Match a skill pipeline, compose and type-check it, then run it with `run_dag`. A failing intermediate step yields `PIPELINE_FAILED` |
| `enable_fanout` | `false` | Append `fanout_prompt_suffix` to the skill prompt so the engine may return a ghdag reply block with `children`; `fanout_children_count` in `mltgnt.bridges.ghdag_bridge` parses how many child tasks were emitted |
| `enforce_status_markers` | `true` | When `true`, P3 and P4 violations become `failed("CONTRACT_VIOLATION")`. LLM skills get at most one repair prompt that may change only the status word (body and declarations stay from the first reply). Script skills and `enable_pipeline` do not get a repair attempt. When `false`, status marker checks are skipped |

`action_args` of the built-in `patrol` action:

| Key | Default | Effect |
|-----|---------|--------|
| `observe_skill` | required | Registered skill that observes. It must be a `run`-type skill (its `run` handler prints the observation JSON) |
| `speak_skill` | required | Registered skill that writes the post. It must not be a `run`-type skill |
| `quiet` | defaults below | Mapping read by `mltgnt.patrol.rules.QuietConfig.from_mapping`. Keys: `active_hours` (`[start, end]`, default `[7, 23]`), `active_weekdays` (ISO weekdays 1-7, default all), `after_user_min` (`30`), `between_posts_min` (`120`), `daily_cap` (`3`), `per_target_daily_cap` (`2`), `speak_windows` (`HH:MM` list, default `["13:00", "17:00", "21:00"]`), `speak_window_minutes` (`30`), `text_max_chars` (`400`). Unknown keys or bad values fail the job |
| `cover_all` | `false` | Boolean. When `true`, the speak reply must target every eligible candidate id |
| `engine`, `model` | unset | Non-empty strings. Applied to the speak skill only; they are removed from the observe step |
| `permission` | `text_only` | Non-empty string. ghdag permission for the speak skill only when omitted in `action_args` (patrol default). Audit lines record the effective value |

Other `action_args` (for example `persona`) are passed to both skills as in the `skill` action.

One patrol run: outside `active_hours` / `active_weekdays` it only writes an audit line. Otherwise it runs `observe_skill`, parses its output as an observation, applies the quiet rules (`mltgnt.patrol.rules.decide`), and, when allowed, runs `speak_skill` with the eligible candidates as upstream input. An invalid reply is retried once with `PATROL_VIOLATION: <code>` (and `PATROL_MISSING_TARGETS: [...]` for `cover_all`) appended. A valid reply is posted, in the thread of the last post about the same target when the reply has exactly one target. Every decision appends one JSON line to `<repo_root>/jobs/audit.jsonl`.

Observation JSON printed by `observe_skill` (`mltgnt.patrol.rules.Observation`):

```json
{
  "busy": false,
  "last_user_at": "2026-01-05T09:30:00+09:00",
  "context": {"any": "object passed through to the speak skill"},
  "candidates": [
    {"id": "inbox-3", "signature": "v1", "urgent": false, "title": "Unread mail", "detail": {}}
  ]
}
```

`busy` (bool) and `candidates` (list) are required. `last_user_at` is an ISO 8601 time with a timezone, or `null`. Each candidate needs a non-empty `id` (unique) and `signature`, and a bool `urgent`. `title` (string) and `detail` (object) are optional. Outside `speak_windows`, a non-urgent target already mentioned today is eligible again only when its `signature` changed. `urgent` targets skip the busy, recent-user, spacing, daily-cap, and speak-window rules, but not acknowledgements or `per_target_daily_cap`. The speak skill receives `{"candidates": [...], "context": {...}}` with only the eligible candidates.

Speak reply (`mltgnt.patrol.contract.parse_reply`): the first line is `PATROL_TARGETS: ["inbox-3"]` (a JSON list of eligible ids, no duplicates), and the rest is the post text (non-empty, at most `text_max_chars`). `PATROL_TARGETS: []` with no text means stay silent.

When a user replies to a patrol post, the host calls `mltgnt.patrol.ack_reply(state_dir, job_id, space, thread, now, *, text=None) -> set[str]`. It marks that post's targets as acknowledged until the end of `active_hours` that day and returns their ids (empty when no post of that job in `space` matches; with `thread=None` the latest post in `space` is used). State lives under `<state_dir>/patrol/<job_id>/`.

When the speak reply contains a declaration with `approval: true`, the post ends with a short approval id and the declaration is stored as pending. Pass the user's reply as `text` to `ack_reply`: an approval word approves it and a cancel word rejects it. The next patrol run executes an approved declaration and posts the result in the same thread. A pending one expires at the end of `active_hours` that day.

When the scheduler has a media client, the patrol post also gets a stamp question in its thread (white_check_mark to approve, `x` to cancel). Register `mltgnt.patrol.asks.patrol_reaction_hook(state_dir, client)` on `HookRegistry.on_reaction` so stamp answers update the same pending approval row. Text replies in the thread still work. When the medium cannot take reactions, the patrol post text is the only approval request.

```yaml
- id: health-check
  mode: interval
  interval_minutes: 30
  action: health_check        # custom action registered with PersonaScheduler(actions=...)
- id: health-followup
  mode: chained
  depends_on: [health-check]
  chain_every_run: true
  action: skill
  action_args:
    skill: triage-health
    persona: guide
    task_timeout_sec: 900
```

## Error Reference

Custom exceptions defined under `src/mltgnt/`:

Each `MltgntError` carries a stable `code` string and an optional `hint` passed to the constructor. CLI failures on stderr use `error[CODE]: <message>` and, when present, a following `hint: ...` line. `argparse` usage errors (unknown option, missing required argument) print `error[USAGE_INVALID]: <message>` and a `hint: run '<command> --help'` line and exit with `2`.

| Exception | Module | Base | `code` | Raised when |
|-----------|--------|------|--------|-------------|
| `MltgntError` | `mltgnt.exceptions` | `Exception` | `MLTGNT_ERROR` (overridable per instance) | Base class. Optional `hint` in `__init__`. `mltgnt run` maps any subclass not listed below to exit code `1`. Exit code `1` codes: `MEMORY_STORE_NOT_FOUND` (`mltgnt memory migrate --chat-dir` does not exist), `DREAM_NOT_FOUND` and `DREAM_CATEGORY_NOT_FOUND` (`mltgnt memory dream forget`). `mltgnt skill catalog` reports catalog build failures with their own code |
| `ConfigError` | `mltgnt.exceptions` | `MltgntError` | `CONFIG_INVALID` | `mltgnt run --components` or `mltgnt schedule run-once --scheduler` is invalid; the scheduler YAML fails to load (`ScheduleConfigError`); a space has more than one `primary` persona in `load_channel_persona_map`; `NotesCommitConfig` values are invalid (code `NOTES_COMMIT_CONFIG_INVALID`); `load_server_config` cannot read the file, finds a non-UTF-8 file or an invalid value (each with a hint), or finds unknown hub server keys (code `HUB_UNKNOWN_KEY`); `mltgnt conversation migrate` cannot write a store directory (code `CONVERSATION_STORE_WRITE_FAILED`) or read a store directory (code `CONVERSATION_STORE_READ_FAILED`); `mltgnt memory migrate --timezone` is not an IANA zone; `mltgnt skill catalog --titles` cannot be read or is not a JSON object; code `ENV_REMOVED`: `mltgnt.skill.runner.run` finds `$REPO_ROOT` in a skill body while host roots are not set and the `REPO_ROOT` environment variable is non-blank, or `thread_persona_store.ttl_days` finds `THREAD_PERSONA_TTL_DAYS` set. Exit code `2` |
| `EngineConfigError` | `mltgnt.exceptions` | `ConfigError`, `ValueError` | `DEFAULT_ENGINE_INVALID` | `system_default_engine` finds a non-blank `MLTGNT_DEFAULT_ENGINE` that is not a valid engine. The hint lists the valid engines |
| `ScheduleConfigError` | `mltgnt.exceptions` | `ConfigError`, `ValueError` | `SCHEDULE_INVALID`, `SCHEDULE_UNKNOWN_KEY` | `load_schedule_jobs` or `ScheduleJob.from_dict` rejects the schedule YAML: broken YAML, wrong types, missing required keys or invalid values (`SCHEDULE_INVALID`); unknown top-level or job keys (`SCHEDULE_UNKNOWN_KEY`, the hint lists the allowed keys) |
| `MediaConfigError` | `mltgnt.exceptions` | `ConfigError`, `ValueError` | `MEDIA_CONFIG_INVALID` | `HubMediaConfig`, `MatrixMediaConfig` or `WebChatMediaConfig` gets an invalid field value; the hint names the field (`field: <name>`) |
| `PatrolConfigError` | `mltgnt.exceptions` | `ConfigError`, `ValueError` | `PATROL_CONFIG_INVALID` | `QuietConfig.from_mapping` (the patrol `quiet` setting) or `Observation.from_json` gets an invalid value; the hint names the field (`field: <name>`) |
| `NotConfiguredError` | `mltgnt.exceptions` | `ConfigError`, `RuntimeError` | `CONVERSATION_NOT_CONFIGURED` | `thread_queue`, `session_store`, or `thread_persona_store` storage is used before `mltgnt.conversation.configure()` |
| `DependencyError` | `mltgnt.exceptions` | `MltgntError` | `DEPENDENCY_FAILED` | Another process holds the PID lock (`DaemonRunner.run`); the persona loader passed to `load_channel_persona_map` fails. Exit code `3` |
| `PersonaValidationError` | `mltgnt.persona` | `MltgntError` | `PERSONA_INVALID` | `load_persona` finds frontmatter that does not parse or has no `persona` key |
| `SkillLoadError` | `mltgnt.skill.models` | `MltgntError` | `SKILL_LOAD_FAILED` | The ghdag tools listing times out, fails, or returns invalid JSON, or a skill names an unknown tool |
| `DeclarationError` | `mltgnt.skill.declarations` | `MltgntError`, `ValueError` | `MLTGNT_ERROR` | `check_declarations` or declaration frontmatter validation fails |
| `SkillIOTypeError` | `mltgnt.bridges.ghdag_bridge` | `MltgntError`, `TypeError` | `SKILL_IO_TYPE_MISMATCH` | `run_dag` or `compose_pipeline` finds a skill I/O type mismatch between steps (turn the check off with `SKILL_IO_TYPECHECK=0`) |
| `ReflectionParseError` | `mltgnt.memory.reflection` | `MltgntError`, `ValueError` | `MLTGNT_ERROR` | `parse_reflection` gets no JSON object, invalid JSON, or fields of the wrong type |
| `WorkLoopDeadline` | `mltgnt.agent.work_loop` (exported by `mltgnt.agent`) | `Exception` | — | For the host's `llm_call` to raise when the time budget is spent. `run_work_loop` catches it and returns `BLOCKED` (`deadline_before_plan` or `deadline`) |

`mltgnt conversation migrate` reports unreadable entries and key collisions on stderr with codes `CONVERSATION_KEY_UNREADABLE` and `CONVERSATION_KEY_COLLISION` and exits `1`. A store directory it cannot read or write is reported with `CONVERSATION_STORE_READ_FAILED` or `CONVERSATION_STORE_WRITE_FAILED` and exits `2`.

Built-in exceptions raised by the public API:

| Exception | Raised by |
|-----------|-----------|
| `ValueError` | `parse_plan`, `SlackMediaConfig` (`chunk_max_chars <= 0`), `SlackClient` (unknown `extra` keys) |
| `TypeError` | `PersonaScheduler` (when `slack` has no `post`), `set_language_pack` |
| `RuntimeError` | `thread_index` and `session_compact` helpers used before `mltgnt.conversation.configure`; `build_app` / `start_socket_mode` when the token variable is unset |
| `ImportError` | The Slack / WebChat app functions when the extra is not installed |

## Public API Stability

Pre-1.0 SemVer policy for git tags:

- Versions follow `0.Y.Z`. A minor release (`0.Y.0`) may change the API. A patch release does not. Changes are recorded in `CHANGELOG.md`.
- The supported surface is subpackage `__all__` lists (the package root `mltgnt.__all__` is intentionally empty), `mltgnt.interfaces` (including `mltgnt.interfaces.media` and `mltgnt.interfaces.hub`), `mltgnt.agent.__all__`, `mltgnt.media.__all__`, the CLI, and the configuration schema described here. Other modules under those packages may change in any minor release.
- A renamed or removed API usually keeps a deprecated alias for at least one minor release. Exceptions are marked `BREAKING` in `CHANGELOG.md`. For example, `0.125.0` added the keyword-only `pack` parameter to `extract_triage_section` and moved the legacy heading aliases into `LanguagePack.persona_section_aliases`.
- Pin an exact tag from [GitHub releases](https://github.com/sumipan/mltgnt/releases) in production (`@<tag>`).

## Deprecated API

No deprecated aliases are exported in the current tree.

## Security

To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

SPDX license identifier from `pyproject.toml`:

MIT (SPDX: `MIT`). See [`LICENSE`](LICENSE).
