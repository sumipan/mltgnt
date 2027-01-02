# mltgnt

**Building blocks for persona agents that live in chat: who they are (persona), what they remember (memory), what they can do (skills), when they act (scheduler and loop), and where they talk (media).**

mltgnt is a Python library. It sits between an execution engine and the application that hosts your agents:

| Layer | Owner | Responsibility |
|-------|-------|----------------|
| Engine | [ghdag](https://github.com/sumipan/ghdag) | DAG execution, LLM engines, VCS sinks |
| Library | **mltgnt** | Domain types and behavior: personas, memory, skills, agent loop, routing, scheduler, conversation state, media (the `MediaClient` contract and the Slack / WebChat / hub implementations) |
| Host | Your application | Processes, credentials, filesystem paths, deployment |

All LLM calls and git commits go out through `mltgnt.bridges`, which is the only package that imports ghdag. mltgnt ships Slack, WebChat, and hub media; your own medium plugs in through the same Protocol, `MediaClient`.

![Status](https://img.shields.io/badge/status-Pre--1.0-orange)
[![version](https://img.shields.io/github/v/tag/sumipan/mltgnt?sort=semver&label=version)](https://github.com/sumipan/mltgnt/releases)

Pre-1.0. A minor release may change the API. See [Public API Stability](#public-api-stability).

## Not

| mltgnt is not | Use instead |
|---------------|-------------|
| An LLM SDK | mltgnt ships no model client. `call_llm` and `run_job` in `mltgnt.bridges.ghdag_bridge` hand the work to ghdag. |
| A DAG engine | Queueing, dependency resolution, cancellation, and job state belong to ghdag. mltgnt builds the steps and waits for the results. |
| A host runtime | The host supplies paths, secrets, and the process layout. `mltgnt run` only starts the components that a host factory returns. |
| A Slack bot | Slack, WebChat, and hub live in this library. Optional extras (`mltgnt[slack]`, etc.) only gate third-party packages; media is part of the core, not an external add-on. Core packages never import `mltgnt.media`. |

## Installation

mltgnt and ghdag are installed from git tags, not PyPI. Python `>=3.14` is required. Replace `<tag>` with a tag from [GitHub releases](https://github.com/sumipan/mltgnt/releases).

```bash
pip install "ghdag @ git+https://github.com/sumipan/ghdag.git@v0.169.0"
pip install "mltgnt @ git+https://github.com/sumipan/mltgnt.git@<tag>"
```

Extras install as `mltgnt[<name>]` in the same pip line form.

| Extra | Adds |
|-------|------|
| `slack` | `slack_sdk>=3.0`, `slack_bolt>=1.18` |
| `webchat` | `fastapi>=0.100`, `uvicorn>=0.20` |
| `webchat-push` | `fastapi>=0.100`, `uvicorn>=0.20`, `pywebpush` |
| `hub` | `fastapi>=0.100`, `uvicorn>=0.20`, `PyYAML>=6.0` |
| `dev` | `pytest>=7.0`, `pytest-timeout>=2.3.1`, `pytest-asyncio>=0.21`, `pytest-cov>=4.0`, `freezegun>=1.2`, `import-linter>=2.0`, `mypy>=1.10`, `ruff>=0.4`, `jsonschema>=4.18`, `mltgnt[hub]`, `mltgnt[webchat-push]`, `httpx>=0.27` |

- Core dependencies: `PyYAML>=6.0`, `scikit-learn>=1.7.2`, `numpy>=2.3.2`, and ghdag.
- Console script `mltgnt` (same as `python -m mltgnt`); ships `py.typed`.
- The Slack and WebChat apps import their third-party packages lazily.
- Optional, undeclared `chromadb`: if importable, appending a memory entry also upserts it into a Chroma collection, and `score_entries` can query a collection passed to it. Without it, scoring uses TF-IDF only.

## Quick Start

This example needs no LLM and no network. It loads a persona, appends a memory entry, runs one persona turn with a scripted reply, and writes a skill that the CLI then checks.

```python
from datetime import UTC, datetime
from pathlib import Path

from mltgnt.agent.persona_turn import PersonaTurnConfig, PersonaTurnHandler
from mltgnt.config import MemoryConfig
from mltgnt.interfaces.turn import TurnInput, TurnResult
from mltgnt.memory import append_memory_entry, read_memory_tail_text
from mltgnt.persona import load_persona

root = Path("quickstart")
agents = root / "agents"
agents.mkdir(parents=True, exist_ok=True)
(agents / "guide.md").write_text(
    "---\npersona:\n  name: guide\n---\n## Background\n\nA calm, concise guide.\n",
    encoding="utf-8",
)

persona = load_persona("guide", persona_dir=agents)
print(persona.name)                              # guide

memory = MemoryConfig(chat_dir=root / "chat", commit_debounce_sec=None)
append_memory_entry(
    memory, "guide", "user", "I prefer bullet points.",
    at=datetime(2026, 1, 1, tzinfo=UTC), source_tag="quickstart",
)
print(read_memory_tail_text(memory, "guide", max_bytes=4096, max_entries=5))

handler = PersonaTurnHandler(
    PersonaTurnConfig(
        persona_dir=agents, jobs_dir=root / "jobs", exec_done_dir=root / "done",
        memory=memory, persona="guide",
    ),
)

def answer(turn: TurnInput) -> TurnResult:
    if turn.text == "Which timezone?":
        return TurnResult(kind="reply", text="- UTC")
    return handler.handle(turn)

result = answer(TurnInput(conversation_id="demo:thread-1", text="Which timezone?"))
print(result.text)                               # - UTC

skill = root / "skills" / "hello"
skill.mkdir(parents=True, exist_ok=True)
(skill / "SKILL.md").write_text(
    "---\nname: hello\ndescription: Say hello.\n---\nGreet the user.\n",
    encoding="utf-8",
)
```

```bash
mltgnt schema show schedule
mltgnt skill lint quickstart/skills
```

See `## CLI Reference` and `## Protocols / Extension Points` for more.

## Concepts

- **Persona**: a Markdown file that defines a character (name, sections, phrases); `mltgnt.persona` loads and validates it, and the turn flow uses it to build prompts.
- **Memory**: per-persona episodic log, semantic store, and dream summaries (`mltgnt.memory`); a reflection job updates it from recent episodes.
- **Skill and `Outcome`**: a skill is a `SKILL.md` file (frontmatter plus prompt) that a persona or job can run; every skill and scheduler action returns an `Outcome` (ok, failed with a code, and so on).
- **Scheduler and job**: a YAML file lists jobs; each job names an action and a schedule, and the scheduler fires due jobs and records the run in a state ledger.
- **Conversation and turn**: a conversation is a media-agnostic thread with a queue, session ledger and persona binding; a turn is one `TurnInput` handled by a `TurnHandler` into a `TurnResult`.
- **Media**: a chat medium (Slack, WebChat, hub) behind the `MediaClient` Protocol; `MediaBridge` turns each inbound `MediaEvent` into one turn and posts the result.
- **Bridges**: adapters to ghdag (LLM calls, DAG jobs, file I/O, git commits, audit hooks) and notes-tree git helpers.

### Skills

A skill is a directory with a `SKILL.md`: YAML frontmatter that declares what the skill needs and returns, and a body.

- **LLM skill**: no top-level `run`. The body is the prompt.
- **Script skill**: has a top-level `run`. The command runs without an LLM, and the body is documentation.

Only `description` is required. `mltgnt schema show skill-frontmatter` prints every key.

Variables in the body of an LLM skill:

| Variable | Value |
|---|---|
| `$ARGUMENTS` | All arguments |
| `$0`, `$1`, ... | One argument, split on single spaces; `$0` is the first; empty when missing |
| `$PERSONA` | Persona name |
| `$SKILL_DIR` | Absolute path of the skill directory |
| `$REPO_ROOT` | `HostRoots.host`; empty when host roots are not set |
| names in `SkillConfig.passthrough_env` | The environment variable, empty when unset |

The names above the last row win over `passthrough_env`. Any other `$NAME` stays as it is. When host roots are not set and the environment variable `REPO_ROOT` is set, a body that uses `$REPO_ROOT` raises `ConfigError` (`ENV_REMOVED`).

### Status line

A reply can end with `PIPELINE_STATUS: <WORD>`. The words a skill may use are listed in `produces.status_markers`; an entry that is also a declaration name is not a status word. Four words are always accepted: `SKIPPED` (the run is skipped), `INVALID_STATE` (the run failed), `REJECTED` and `ALREADY_APPLIED` (the run is ok).

In a scheduled skill job, when the skill declares words and the line is missing or has another word, an LLM skill is asked once more for the status word only; the rest of the first reply is kept. A script skill is not asked again. If the word is still missing or unknown, the run fails with `CONTRACT_VIOLATION`. A skill that declares no words is not checked, and `enforce_status_markers: false` turns the check off (see [Scheduler jobs](#scheduler-jobs)).

### Declarations and commands

A declaration lets the LLM ask for an action without running it. The LLM writes `NAME: <payload>` on its own line, and mltgnt runs the declared handler.

- The last argument of the handler is the path of a JSON file with `name`, `payload` and `context`.
- The handler prints a JSON object. `text` (a string) and `artifacts` (a list of strings) are read from it, and both may be left out. A non-zero exit code, empty output, or output that is not such an object fails the run with `DECLARATION_FAILED`.
- A declaration with `approval: true` must have `run`, and runs only after a person approves it (see [Patrol](#patrol)). In a chat turn, the host passes the body and lines from `split_declarations` to `mltgnt.skill.chat_approval.post_approval_ask(client, chat_approval_store(state_dir), space=..., thread=..., body=..., lines=..., context=..., audience=..., now=..., extra=...)`; `extra` (optional, for example the persona display name and icon) is passed to `client.post` for the question, the "not run" notice and the result posted after approval, and is stored with the approval; one reply makes one reaction question that lists every pending action, and `audience` (required, never empty) names who may approve. The host registers `chat_approval_reaction_hook(state_dir, client, skills=..., jobs_dir=..., exec_done_dir=...)` on `HookRegistry.on_reaction` and calls `expire_asks(client=client, store=chat_approval_store(state_dir), receivers=(), now=now)` on a timer. The question lasts 24 hours (`CHAT_APPROVAL_LIFETIME`; pass `expires_at` to change it). The approve reaction runs every line once, in reply order, and posts the result in the thread; cancel, expiry or a reaction from outside the audience runs nothing. A typed reply is not an approval on this path. After the call the handler returns the reply to the bridge: when `ChatApprovalPost.message_id` is set, return `TurnResult(kind="reply", text=body, posted_message_id=post.message_id, post_options=...)`; the bridge does not post again, records `body` in the history, marks the message done and runs `after_post` with that id. When `message_id` is `None` (the post failed), return an ordinary `TurnResult(kind="reply", text=body)`; the bridge tries to post the body once and marks the message failed if that also fails. Nothing is stored for approval then. When the medium cannot take reactions, the user gets the reply with a "not run" line and nothing is stored. `post_approval_ask` also takes `persona_id` (stored with the question) and `chat_approval_reaction_hook` takes `start_turn` (pass `bridge.start_turn`). When a declaration has `continue_turn: true`, and the approve reaction ran every line with status done, the hook calls `start_turn` once with the follow-up text (`chat_approval_follow_up_text`, one `chat_approval_follow_up_line` per declaration) instead of posting the result text, so the persona goes on in the same thread. Each approved question keeps a progress record under `<state_dir>/chat-approval-asks/runs/`, so a run that stopped (restart, crash) can go on: the host calls `resume_approved_asks(state_dir, client, skills=..., jobs_dir=..., exec_done_dir=...)` (same arguments as the hook) once after start-up and on the timer where it calls `expire_asks`. It runs only the lines without an outcome, never runs a finished line again, shows a line that was running at the stop as interrupted (`chat_approval_interrupted_line`), and when the question has expired it runs nothing and posts what ran and what did not (`chat_approval_resume_expired_line`). Questions answered before this record existed are left alone. If `start_turn` is not passed, returns `"failed"` or raises, or a line did not run, the result text is posted as before. If a skill or declaration changed or was removed before the answer, no line runs.

`commands` are tools the LLM may call while it writes the reply. Host commands registered in `SkillConfig.named_commands` for a capability in the skill's `requires` are tools too. When the engine supports a list of allowed tools, mltgnt puts the commands in that list, next to the default tools (`Read`, `Edit`, `Write`, `Glob`, `Grep`, `LS`, `Skill` and `Bash` patterns such as `ls`, `cat`, `find`, `git` and `rm`; see `_DEFAULT_FILE_TOOLS` in `mltgnt.bridges.permission`) and the MCP tools of the skill's capabilities. For other engines, the LLM writes the call in a fenced `mltgnt-tool` block and mltgnt runs it, up to 4 calls; one more call fails with `COMMAND_TOOL_ROUNDS_EXCEEDED`. A reply may hold only one `mltgnt-tool` block: a reply with more than one runs none of them, the LLM gets `COMMAND_TOOL_MULTIPLE_CALLS` as the tool result, and the refused reply uses one of the 4 calls. The default tools are allowed for every persona, also one with `skills: []`; `find` (`-exec`), `git` (aliases, hooks) and `rm` can run programs or delete files that no skill declares, so the skill list is not a sandbox (see [SECURITY.md](SECURITY.md)). A scheduled `skill` job without `permission` gets the commands of the persona's `skills` plus those of the skill it runs: key absent = all skills, `skills: []` = only the skill it runs, a non-empty list = those plus the running skill. In chat turns: key absent = all skills, `skills: []` = none, a list = those skills.

### Checking a skill

`mltgnt skill lint <dir>` checks the frontmatter against the schema and these rules:

| Code | Severity | Checks |
|---|---|---|
| `V3` | error | When `name` is set, it matches the directory name |
| `V13` | note (shown with `--all`) | A skill with `scripts/` has a `README.md` |
| `V14` | error | A skill with `scripts/` declares `side_effects` |
| `V17` | error | `side_effects.writes` paths are relative to the host root and do not start with `/` or `~` |
| `V18` | error | A `consumes` producer exists in the same tree |
| `V19` | error | Relative `run` paths (top level, `turn_context`, declarations, commands) exist, and a command name belongs to one skill |

The command exits 1 when it prints an error line; warnings and notes do not change the exit code.

`side_effects` does not block writes. The scheduler uses `side_effects.writes` to audit what a run wrote and to choose the notes files to commit (see [Notes commit](#notes-commit)).

`mltgnt skill portable` gives each skill a stage: `2` when nothing ties it to a host, `1` when only `scripts/_host.py` does, `0` otherwise.

### Patrol

A patrol job looks at something regularly and speaks only when it is worth it. The observe skill returns candidates, code decides which of them may be mentioned now, and the speak skill writes the post about those.

- **The decision is made per candidate.** A candidate is left out when the user replied in the thread of a patrol post about it today (until the end of `active_hours`), it reached its daily limit, it waits for an approval, or the quiet rules apply (busy, the user wrote recently, a recent post, the daily post limit). The quiet rules do not apply to an `urgent` candidate. A candidate that was already mentioned comes back outside the speak windows only when its `signature` changes.
- **An approval covers one action.** A post can propose one declaration with `approval: true`. It expires at the end of `active_hours`. Set `action_args.approvers` to limit who can approve or cancel (stamp and text reply); stamps from other authors leave the question open.
- **The answer is applied at the next run.** Approved actions run at the start of the next patrol run, before the active hours check, and the result (or `<NAME>: failed`) is posted in the same thread. An approval is marked `running` before the action starts, so it runs at most once; when a run stopped in the middle, the next run does not run it again, sets it to `failed` and posts `[<id>] <NAME>: interrupted; it may or may not have run`. A result post that fails is logged and not retried. A text answer (approve, cancel) closes the question: a stamp on it afterwards is ignored, the message is not changed to "Chosen: ..." and nothing runs; the question ends as expired.
- **A rejected proposal stays quiet** while the candidate has the same `signature`. A pending proposal holds its candidate whatever the `signature`.

### Before the scheduler starts

The scheduler checks the enabled jobs at startup and refuses to start when:

- a skill job's skill has a declaration without `run` or `memory`, and the host registered no receiver for it in `declaration_receivers` (`SKILL_DECLARATION_INVALID`)
- a skill job's skill has `requires`, and `SkillConfig(provided_capabilities=...)` is not set (`SKILL_REQUIRES_UNCHECKED`)
- a `chained` job without `every_day_at` depends on a job that writes no daily state (`mode: interval` or `chain_every_run: true`), and `chain_every_run` is not set on the chained job

A missing capability, environment variable (`env_passthrough`) or program (`bin`) is different: the scheduler starts, and that run is skipped with `REQUIRES_UNMET`.

## Architecture

### Packages

All packages live under `src/mltgnt/`.

| Package | Role |
|---------|------|
| `agent` | Persona turn flow (`PersonaTurnHandler`) and session resume decisions |
| `ask` | Stamp-based questions posted to chat media, with file-backed state and receivers |
| `bridges` | ghdag integration: LLM calls, DAG submission and cancel requests, file I/O, VCS commits, audit hooks |
| `cli` | `mltgnt` entry point: `run`, `memory` (`dream show`, `dream forget`, `migrate`), `skill` (`lint`, `explain`, `fence`, `import-fence`, `portable`, `catalog`), `hub serve`, `schedule run-once`, `conversation migrate`, `persona fence`, `schema show` |
| `config` | Frozen config dataclasses and `LanguagePack` |
| `conversation` | Per-conversation queue, session ledger, thread index, persona bindings, store migration |
| `daemon` | `DaemonComponent` contract for long-lived media and scheduler processes (`mltgnt run` supervises them) |
| `interfaces` | Dependency-free DTOs and Protocols (`media`, `turn`, `hub`, `events`) |
| `media` | `MediaBridge` core (`_core`, shared `jsonl_store`) plus `slack`, `webchat`, and `hub` adapters |
| `memory` | Episodic log, semantic store, dream summaries, reflection, search, migration |
| `patrol` | Quiet-hours patrol gate, observation/speak skill pair, post targets, reply inbox, and `ack_reply` state helpers |
| `persona` | Markdown persona loading, validation, compression, prompt execution |
| `routing` | Space-to-persona resolution, triage helpers, agentic skill discovery |
| `scheduler` | YAML-driven jobs. Always on: `noop`, `skill`, `patrol`. Optional: `memory_dream` (a memory config is given), `memory_reflect` (a memory config with `chat_memory_dir`), `turn` (a `turn_handler` is given). State pruning; application work runs as a script-only skill (`action: skill`) |
| `schemas` | Bundled JSON Schema documents (shown by `mltgnt schema show`) |
| `skill` | Skill discovery, matching, lint rules, variable substitution, execution, catalog |

### Memory in the prompt

When `PersonaTurnConfig.memory` is set, `build_memory_context` builds the memory part of the prompt without calling an LLM. It has up to three sections:

1. **Core**: active entries of the semantic store, up to `core_max_bytes`. `caveat` and `commitment` entries are always included, even when they alone exceed the limit (a warning is logged). The space left is filled with `preference`, `self`, `fact` and `reflection` entries, in this order, newest first; an entry that does not fit is skipped.
2. **This thread**: the last `thread_tail_entries` episodes of the thread. `PersonaTurnConfig` sets this to 0, so the section is off unless you set it.
3. **Other threads**: episodes of other threads from the last `recent_hours`, at most `recent_entries` in total and `recent_per_thread_entries` per thread, then the newest that fit in 2,000 characters (an episode longer than 1,200 characters is cut). `recent_scope` decides which threads: `thread` (default) adds none, `peer` adds those with the same `author_id` (none when the turn has no `author_id`), `persona` adds all. Use `peer` where several people talk to one persona.

If the memory cannot be read during a turn, a warning is logged and the turn goes on without it. For the fields see [Public API](#public-api); for the files see [Memory files](#memory-files).

### Reflection

A `memory_reflect` job lets an LLM read new episodes and update the semantic store of each persona. Personas are handled one after another; a failed LLM call or a bad reply for one persona does not stop the others. See [Scheduler jobs](#scheduler-jobs) for the job settings.

1. Take the episodes after the saved position, oldest first, up to `max_chars` characters (default 100,000). Episodes with the same timestamp are not split. The rest is left for the next run.
2. Ask the LLM, as a ghdag job, which entries to add, which to supersede, and for a short reflection.
3. Check the reply: valid JSON, the kind and subject of each entry, at most 5 additions, only ids of active entries to supersede, and at most 1,024 bytes of `caveat` and `commitment` entries after the reply.
4. If the check fails, ask once more with the list of problems. The second reply is checked without the two size limits; when it has more than 5 additions, the ones after the fifth are dropped.
5. Apply the reply: supersede, then add (an addition that is invalid, a duplicate, or of kind `reflection` is skipped), then store the reflection as a `reflection` entry. Superseded entries stay in the file but are no longer active. Only the newest 7 reflections stay active. Then save the position and reset the failure count.

When a persona fails, its position does not move, so the same episodes are read again next time, and its failure count goes up by one. The job fails with `REFLECT_FAILED` when a persona has failed `failure_threshold` times in a row (default 3).

Names in `personas` or `exclude` that match no persona are a `USAGE_ERROR` that names them and lists the known personas; nothing runs. Only a bad reply gets the one repeat call: a failed write to the semantic store is not retried. A persona file that exists but cannot be loaded, or any other error for one persona (for example an unreadable episode file), fails that persona and is logged and audited with its reason; the other personas still run, and the job ends with `REFLECT_FAILED` naming each failed persona. A persona with no persona file uses the default engine.

### One turn

`PersonaTurnHandler.handle` works in this order:

1. Choose the persona: `persona_by_space` first, then `persona`.
2. Build the prompt: memory, the history of the conversation, the message, the attachments of `TurnInput` (one line each with the name and `uri`; an attachment without a `uri` gets a line that says it could not be read), the instruction, the `turn_context` text of the skills, and `extend_prompt`. The history is limited to `history_turns` messages and 6,000 characters; the newest are kept.
3. Run the LLM as a ghdag task. On failure, `on_error` may choose the reply; otherwise the reply is `(error: <code>)`, and the turn is not written to the episodes. Either way the returned `TurnResult` has `error` set to the code (the reply text is unchanged).
4. `postprocess` may change the reply or return a `RewriteRequest`. A rewrite adds the `addendum` to the prompt and runs the LLM again. After `max_rewrites` rewrites (default 0), or when a rewrite run fails, the `fallback` of the request is used.
5. Write the turn to the episodes, unless `memory` is not set, the reply is empty, or `TurnInput.record` is false.

With `session_mode="resume"`, the next turn continues the engine session of the previous one and sends only what is new: the current time, the memory part only when it changed, the history after this persona's last reply, the message, its attachments, and the `turn_context` and `extend_prompt` text. A new session is started when:

- there is no earlier session for this conversation, persona, engine and model (`new`)
- the last turn is older than `session_idle_max_sec` (`idle`)
- the session already has `session_turns_max` turns (`turns`)
- the persona text or the instruction changed (`fixed_changed`)
- the history is not empty but has no earlier reply of this persona (`history_gap`)

When the engine cannot continue the session, the same turn is run once more in a new session with the full prompt. For media-specific settings see [Media settings](#media-settings).

### After a restart

`MediaBridge` keeps a record of each running turn, with the process id and a token created once per process, in `MediaConfig.pending_dir`, and deletes it when the turn ends. When a new `MediaBridge` starts, it looks in the background for records whose process is gone:

- If the LLM task was already queued, it waits for the task until the original deadline and posts the task output to the same thread with the persona display name and icon from the persona's `ops.slack` frontmatter (Slack uses them, webchat ignores them, and a client that rejects them gets the post without them). `postprocess` does not run, and the turn is not written to the episodes.
- If the task output holds an `mltgnt-tool` block (closed or not), it does not post the output and does not run the tool. It posts `turn_interrupted_text` with the same options, marks the messages failed and stores no assistant reply.
- Otherwise, or when the task did not succeed, it posts `LanguagePack.turn_interrupted_text` (with the same display options), which asks the user to send the message again (see [LanguagePack](#languagepack)).

In both cases, messages that arrived in the meantime are handled as the next turn.

A record with the current process id but another token (for example after a container restart that reuses the pid) is recovered as well; a record with the current id and token belongs to a live turn and is left alone. When the recovery of one record fails, the error is logged and the other records are still handled.


### Modules

Inventory of the `src/mltgnt/**/*.py` modules (roles from module docstrings). Package `__init__` modules that only re-export names are omitted; see [Public API](#public-api). `mltgnt.__main__` makes `python -m mltgnt` work.


| Module | Responsibility |
|--------|----------------|
| `mltgnt.__init__` | mltgnt — building blocks for persona agents that live in chat (persona, memory, skills, scheduler and loop, media). |
| `mltgnt.__main__` | Console-script entry: calls `mltgnt.cli.main.main` for `python -m mltgnt`. |
| `mltgnt._atomic_write` | Atomic text write that keeps the mode of an existing file (wraps `ghdag.io.atomic_write_text`). |
| `mltgnt._fence_common` | Shared fence scan helpers (outside importlinter layers). |
| `mltgnt._punctuation` | Unicode-property punctuation predicates shared across packages. |
| `mltgnt._source_markers` | Internal helpers for leading source-origin marker lines in assistant text. |
| `mltgnt._turn_display` | Internal channel that carries the persona post options from `PersonaTurnHandler` to `MediaBridge`. |
| `mltgnt.agent.__init__` | mltgnt.agent — persona turn flow (see mltgnt.agent.persona_turn). |
| `mltgnt.agent.persona_turn` | Standard one-turn persona conversation flow. |
| `mltgnt.agent.turn_session` | Session resume decisions for persona turns. |
| `mltgnt.ask.__init__` | Stamp-based questions for chat media. |
| `mltgnt.ask.service` | Ask posting and reaction handling (`post_ask`, `answer_from_reaction`, `expire_asks`). |
| `mltgnt.ask.store` | Persistent ask state (file-backed). |
| `mltgnt.bridges.files_adapter`, `mltgnt.bridges.llm_adapter`, `mltgnt.persona.frontmatter`, `mltgnt.persona.loader`, `mltgnt.persona.registry`, `mltgnt.persona.runner`, `mltgnt.persona.schema`, `mltgnt.routing.triage` | No module docstring. |
| `mltgnt.bridges.ghdag_bridge` | mltgnt.bridges.ghdag_bridge — wrapper around TaskQueue + wait_for_result. |
| `mltgnt.bridges.notes_git` | Git snapshot and path-scoped commits for the notes tree (internal). |
| `mltgnt.bridges.permission` | Assemble persona job permissions from host skills. |
| `mltgnt.cli.conversation` | mltgnt.cli.conversation — conversation store migration subcommands. |
| `mltgnt.cli.hub` | mltgnt.cli.hub — hub serve subcommand. |
| `mltgnt.cli.main` | Builds the root `argparse` tree and routes to subcommand handlers. |
| `mltgnt.cli.memory` | mltgnt.cli.memory — memory dream show/forget and migrate subcommands. |
| `mltgnt.cli.persona` | mltgnt.cli.persona — persona fence subcommand. |
| `mltgnt.cli.run` | `mltgnt run` implementation: host factory, daemon components, process lifecycle. |
| `mltgnt.cli.schedule` | `mltgnt schedule run-once`: run one scheduled job via a host scheduler factory. |
| `mltgnt.cli.schema` | mltgnt.cli.schema — show bundled JSON Schema documents. |
| `mltgnt.cli.skill` | mltgnt.cli.skill — skill lint and explain subcommands. |
| `mltgnt.config.__init__` | mltgnt.config — host-independent configuration dataclasses. |
| `mltgnt.config.language` | mltgnt.config.language — language-pack dataclass for locale-specific vocabulary. |
| `mltgnt.conversation.__init__` | mltgnt.conversation — media-agnostic conversation layer. |
| `mltgnt.conversation.migrate` | Conversation store format version and migration. |
| `mltgnt.conversation.session_compact` | Automatic compaction of conversation logs. |
| `mltgnt.conversation.session_store` | Conversation-layer session ledger and turn log. |
| `mltgnt.conversation.thread_index` | Conversation-layer thread index. |
| `mltgnt.conversation.thread_persona_store` | JSONL persistence for conversation-bound personas. |
| `mltgnt.conversation.thread_queue` | Conversation-layer wait queue. |
| `mltgnt.daemon._pidlock` | PID file lock used internally by `DaemonRunner`: an exclusive `fcntl.flock` on the PID file, released by the OS when the process exits (including a crash or `SIGKILL`). The PID written into the file is informational only; `holder_pid()` reads it for error messages and returns `None` when it cannot (missing, empty, not a positive number). Without `fcntl` (Windows) it falls back to checking whether the recorded PID is alive. |
| `mltgnt.daemon._runner` | Supervises registered `DaemonComponent`s with restart/backoff on exit. |
| `mltgnt.env` | Single owner of process environment reads for src/mltgnt. |
| `mltgnt.exceptions` | mltgnt.exceptions — shared exception type hierarchy. |
| `mltgnt.interfaces.events` | Run events (`RunEvent`), the `EventReceiver` callable type and `emit_event`. |
| `mltgnt.interfaces.hub` | Hub envelope types and transport boundary (no media-layer imports). |
| `mltgnt.interfaces.id_map` | Opaque conversation id <-> (space, thread) mapping. |
| `mltgnt.interfaces.media` | Media-agnostic client contract (`MediaClient` / `Status`). |
| `mltgnt.interfaces.persona` | Persona-related DTOs shared across layers (no upward imports). |
| `mltgnt.interfaces.turn` | Conversation-layer boundary types (neck: TurnInput / TurnResult) and TurnHandler Protocol. |
| `mltgnt.interfaces.types` | L1 DTO — type definitions for the interfaces layer. |
| `mltgnt.media.__init__` | Media layer (Slack / WebChat implementations live in submodules). |
| `mltgnt.media._core.bridge` | Media-agnostic flow of one turn: MediaEvent -> admit -> TurnHandler -> post -> finalize. |
| `mltgnt.media._core.component` | Supervise a media bridge: run it, report each exit, restart with backoff. |
| `mltgnt.media._core.config` | Settings shared by media implementations. Implementations subclass MediaConfig. |
| `mltgnt.media._core.hooks` | Host hook points around one media turn. |
| `mltgnt.media._core.jsonl_store` | Append-only JSONL message store (one file per day). Shared by webchat and hub. |
| `mltgnt.media._core.pending` | Pending-request metadata store (one JSON file per request id). |
| `mltgnt.media._core.reply_recorder` | Inbound hook that records human thread replies into the patrol inbox. |
| `mltgnt.media._core.sanitizer` | Pure helpers that strip internal markers from an agent result before posting. |
| `mltgnt.media._core.thread_reactions` | Reaction layer of the conversation wait queue: admit result -> message status. |
| `mltgnt.media._core.types` | Media-agnostic inbound / outbound message types. |
| `mltgnt.media.hub.__init__` | Hub medium: multi-host JSONL message relay (no slack/webchat imports). |
| `mltgnt.media.hub.client` | HubClient (MediaClient) and urllib-based HubTransport. |
| `mltgnt.media.hub.config` | Hub media client / subscriber settings (stdlib only; no FastAPI import). |
| `mltgnt.media.hub.guard` | Pure guard checks for hub message posting (no I/O). |
| `mltgnt.media.hub.inbound` | Hub envelope rows -> MediaEvent (no FastAPI). |
| `mltgnt.media.hub.server` | FastAPI hub server: per-room JSONL stores and bearer auth. |
| `mltgnt.media.hub.subscriber` | Poll hub rooms and deliver inbound messages to a host handler. |
| `mltgnt.media.slack.__init__` | Slack media implementation. Import from the submodules (requires the ``slack`` extra at runtime). |
| `mltgnt.media.slack.app` | Slack Bolt App factory and Socket Mode start-up. Bolt is imported lazily. |
| `mltgnt.media.slack.client` | SlackClient: MediaClient implementation over a Slack WebClient. |
| `mltgnt.media.slack.config` | Slack-specific media settings. |
| `mltgnt.media.slack.history` | Text extraction from Slack messages (blocks / attachments / tables) and thread fetch. |
| `mltgnt.media.slack.inbound` | Slack event dict -> MediaEvent. |
| `mltgnt.media.slack.media_store` | Download image files attached to a Slack event and store them locally. |
| `mltgnt.media.slack.mrkdwn` | Markdown -> Slack mrkdwn conversion. |
| `mltgnt.media.webchat.__init__` | WebChat media implementation. Import from the submodules (the app requires the ``webchat`` extra). |
| `mltgnt.media.webchat.app` | FastAPI app of the WebChat medium. FastAPI / uvicorn are imported lazily. It has no authentication and trusts `author` from the request body; see [SECURITY.md](SECURITY.md) before exposing it. |
| `mltgnt.media.webchat.client` | WebChatClient: MediaClient implementation over the WebChat store. |
| `mltgnt.media.webchat.config` | WebChat-specific media settings. |
| `mltgnt.media.webchat.files` | Image files attached to WebChat messages. |
| `mltgnt.media.webchat.inbound` | WebChat ``POST /messages`` body -> MediaEvent. |
| `mltgnt.media.webchat.push` | Web Push subscription store, validation, and tail worker for WebChat. |
| `mltgnt.media.webchat.pwa` | PWA manifest, service worker source, and icon resolution for WebChat. |
| `mltgnt.media.webchat.store` | Append-only message store: one ``YYYY-MM-DD.jsonl`` file per day, one JSON row per line. |
| `mltgnt.media.webchat.ui` | Static single-page UI of the WebChat medium (served by ``GET /``). |
| `mltgnt.memory._chroma` | Semantic search backend using a Chroma vector DB. |
| `mltgnt.memory._commit` | mltgnt.memory._commit — debounced git commits of memory files. |
| `mltgnt.memory._format` | mltgnt.memory._format — parse and format memory files. |
| `mltgnt.memory._scoring` | Scoring via cosine similarity. |
| `mltgnt.memory._tfidf` | TF-IDF-based text vectorization. |
| `mltgnt.memory.api` | mltgnt.memory.api — path resolve, lock, append, read (CRUD). |
| `mltgnt.memory.archive` | mltgnt.memory.archive — move old episodes to monthly archive files. |
| `mltgnt.memory.context` | mltgnt.memory.context — deterministic memory context assembly. |
| `mltgnt.memory.core_render` | mltgnt.memory.core_render — render the always-loaded memory core. |
| `mltgnt.memory.dream.__init__` | mltgnt.memory.dream — dream.json synthesis API. |
| `mltgnt.memory.dream._format` | mltgnt.memory.dream._format — DreamSection / DreamSummary and JSON conversion. |
| `mltgnt.memory.dream.api` | mltgnt.memory.dream.api — read/write dream.json. |
| `mltgnt.memory.dream.selector` | mltgnt.memory.dream.selector — select personas for synthesis. |
| `mltgnt.memory.dream.synthesizer` | mltgnt.memory.dream.synthesizer — synthesize DreamSummary via LLM. |
| `mltgnt.memory.episodes` | mltgnt.memory.episodes — append user/assistant turn pairs to episodic memory. |
| `mltgnt.memory.migrate` | mltgnt.memory.migrate — move a memory store to format version 2 and remove legacy tool-trace paragraphs. |
| `mltgnt.memory.reflect_job` | mltgnt.memory.reflect_job — deterministic collect / validate / apply steps of the reflection job. |
| `mltgnt.memory.reflection` | mltgnt.memory.reflection — reflection prompt, parser and applier. |
| `mltgnt.memory.scoring` | mltgnt.memory.scoring — public access to `score_entries` / `ScoredEntry` (loads numpy). |
| `mltgnt.memory.semantic` | mltgnt.memory.semantic — semantic memory store (``semantic.jsonl``). |
| `mltgnt.memory.tools` | mltgnt.memory.tools — ``remember`` / ``recall`` / ``forget`` tool executor. |
| `mltgnt.memory.turn_records` | Episode dedupe keys and tool trace formatting for turn records. |
| `mltgnt.patrol.asks` | Patrol stamp asks (`patrol_ask_store`, `apply_patrol_ask_answer`, `patrol_reaction_hook` for `HookRegistry.on_reaction`). |
| `mltgnt.patrol.contract` | Patrol speak reply parsing (`Reply`, `Violation`, `parse_reply`). |
| `mltgnt.patrol.replies` | JSONL inbox for human thread replies (patrol ack pipeline). |
| `mltgnt.patrol.rules` | Pure patrol gate rules (`QuietConfig`, `Observation`, `decide`). |
| `mltgnt.patrol.state` | Per-job patrol post and ack state under `<state_dir>/patrol/<job_id>/`. |
| `mltgnt.persona.__init__` | mltgnt.persona — persona management module |
| `mltgnt.persona._fence` | Host persona-name fence checks (private). |
| `mltgnt.persona.extractor` | mltgnt.persona.extractor — H2 section parse and light/heavy text extract. |
| `mltgnt.persona.phrases` | mltgnt.persona.phrases — read ops.phrases. |
| `mltgnt.persona.types` | mltgnt.persona.types — persona-layer boundary data. |
| `mltgnt.routing.__init__` | mltgnt.routing — space → persona routing (media-agnostic). |
| `mltgnt.routing.channel_router` | Resolves a channel or space id to a persona via routing tables. |
| `mltgnt.scheduler.__init__` | mltgnt.scheduler — job dispatch core + YAML parser. |
| `mltgnt.scheduler.actions.dream` | mltgnt.scheduler.actions.dream — memory_dream schedule action. |
| `mltgnt.scheduler.actions.patrol` | Patrol observe/decide/speak/post action. |
| `mltgnt.scheduler.actions.reflect` | Scheduler `memory_reflect` action: per-persona reflection via DAG jobs. |
| `mltgnt.scheduler.actions.skill` | Runs a scheduled skill step; optional fan-out uses ghdag reply blocks. |
| `mltgnt.scheduler.actions.turn` | `turn` schedule action: runs a `TurnHandler` for a scheduled job. |
| `mltgnt.scheduler.base_runner` | mltgnt.scheduler.base_runner — shared ABC for the tick loop. |
| `mltgnt.scheduler.fanout` | `fanout_prompt_suffix`: prompt appendix for ghdag `children` reply blocks. |
| `mltgnt.scheduler.loader` | Parses scheduler YAML into validated job definitions. |
| `mltgnt.scheduler.models` | Scheduler job, schedule, and action dataclasses. |
| `mltgnt.scheduler.runner` | Tick loop: fire due jobs and invoke registered actions. |
| `mltgnt.scheduler.state` | Persisted run ledger, pruning, and idempotency keys. |
| `mltgnt.schemas.__init__` | Bundled JSON Schema documents for mltgnt metadata. |
| `mltgnt.skill.__init__` | mltgnt.skill — load and run Markdown-based skill files. |
| `mltgnt.skill._fence` | Host skill-name fence checks (private). |
| `mltgnt.skill._import_fence` | Skill script import fence checks (private). |
| `mltgnt.skill._portable` | Portable skill stage checks (private). |
| `mltgnt.skill.chat_approval` | Reaction approval for `approval: true` declarations of a chat reply (`post_approval_ask`, `chat_approval_reaction_hook`, `resume_approved_asks`, `chat_approval_store`). |
| `mltgnt.skill.catalog` | Build a skills catalog from git history and SKILL.md at a fixed revision. |
| `mltgnt.skill.command_tools` | Skill command declarations as LLM-invoked tools. |
| `mltgnt.skill.commands` | mltgnt.skill.commands — SKILL.md commands frontmatter parse and argv resolution. |
| `mltgnt.skill.context` | mltgnt.skill.context — build extra_context from knowledge + memory. |
| `mltgnt.skill.declarations` | mltgnt.skill.declarations — SKILL.md declaration lines: split, check, and run. |
| `mltgnt.skill.turn_context` | SKILL.md turn_context frontmatter: parse, and collect the text for a conversation turn. |
| `mltgnt.skill.lint` | mltgnt.skill.lint — structural validation of SKILL.md frontmatter (rules V1-V29 in `mltgnt.skill.rules`). |
| `mltgnt.skill.loader` | mltgnt.skill.loader — glob SKILL.md and parse frontmatter. |
| `mltgnt.skill.models` | mltgnt.skill.models — SkillMeta / SkillFile dataclass definitions. |
| `mltgnt.skill.outcome` | Structured `Outcome` for skill and scheduler boundaries. |
| `mltgnt.skill.requires` | SKILL.md `requires` frontmatter parsing and `missing_requires` checks. |
| `mltgnt.skill.rules` | Skill lint rules table (shape-external checks). |
| `mltgnt.skill.runner` | mltgnt.skill.runner — variable substitution and prompt composition. |
| `mltgnt.skill.schema` | JSON Schema validation for SKILL.md frontmatter. |
| `mltgnt.skill.script_loader` | Import a skill script without module name clashes. |
| `mltgnt.skill.signals` | Split skill output into body, status lines, and declarations. |

## Configuration

mltgnt hardcodes no host paths; every directory comes from a config object or a function argument. When a setting has several sources, an explicit function argument wins over the config object, and the config object wins over the built-in default.

### Environment variables

| Variable | Read by | Default | Effect |
|----------|---------|---------|--------|
| names in `SkillConfig.passthrough_env` | `mltgnt.skill.runner` | empty | Replaces `$KEY` in skill bodies. Undeclared `$KEY` stay as is. Built-in keys win over passthrough |
| names in a skill's `env_passthrough` frontmatter | `mltgnt.skill.requires`, `mltgnt.skill.turn_context` | - | Each unset name is added to the missing requirements as `env:<NAME>`. Used by top-level `run` (script-only skills) and by `turn_context.run`, where the names are kept even if `task_env_deny` matches them |
| `MLTGNT_DEFAULT_ENGINE` | `mltgnt.persona.schema.system_default_engine` | unset | Must stay unset; if set, `EngineConfigError` (code `ENV_REMOVED`). Use `ops.engine` in the persona definition |
| name in `SlackMediaConfig.bot_token_env` | `mltgnt.media.slack.app.build_app` | - | Slack bot token. If unset or empty, `RuntimeError` is raised |
| name in `SlackMediaConfig.app_token_env` | `mltgnt.media.slack.app.start_socket_mode` | - | Slack app-level token. If unset or empty, `RuntimeError` is raised |
| name in `HubMediaConfig.token_env` | `mltgnt.media.hub.client` | - | Bearer token the hub client sends |
| names in the `token_env` mapping (host id to variable name) of the hub server YAML | `mltgnt.media.hub.server.load_server_config`, `create_app` | - | Bearer token for each host id. Each variable must be set and non-empty, and each host needs a distinct token (two hosts sharing a token value is a `ConfigError`) |
| `THREAD_PERSONA_TTL_DAYS` | `mltgnt.conversation.thread_persona_store.ttl_days` | unset | Must stay unset; if set, `ConfigError` (code `ENV_REMOVED`). Use `ConversationConfig.thread_persona_ttl_days` |
| `REPO_ROOT` | `mltgnt.skill.runner` | unset | Must stay unset; if set, `ConfigError` (code `ENV_REMOVED`). Use `HostRoots.host` |

ghdag's sink configuration (`.ghdag/vcs.yml`, `sinks.memory`) decides whether memory files are committed; see [ghdag project settings](https://github.com/sumipan/ghdag#project-settings-ghdag).
Commits are debounced per path by `MemoryConfig.commit_debounce_sec`; paths still pending are committed when the interpreter exits normally.

### Config dataclasses (`mltgnt.config`)

All of them are frozen dataclasses.

| Class | Required fields | Optional fields (default) |
|-------|-----------------|---------------------------|
| `PersonaConfig` | - | `weight_map` (copy of `DEFAULT_WEIGHT_MAP`), `section_aliases` (copy of `get_language_pack().persona_section_aliases` when the config is built; empty with `EN`), `exclude_stems` (`frozenset()`) |
| `MemoryConfig` | `chat_dir` | `chat_memory_dir` (`None`), `inject_max_bytes` (`10240`), `inject_max_entries` (`12`), `preferences_max_bytes` (`5120`), `lock_timeout_sec` (`30.0`), `lock_stale_threshold_sec` (`None`; unused, logs a warning when set), `raw_days` (`7`), `mid_weeks` (`3`), `compact_threshold_bytes` (`40960`), `compact_target_bytes` (`25600`), `preferences_section_name` (`"User’s preferences and tendencies"`), `protected_layers` (`("caveat",)`), `dream_model` (`""`), `dream_engine` (`""`), `use_dream_summary` (`False`), `dream_dir_name` (`"memory"`), `commit_debounce_sec` (`300.0`), `global_dream_exclude_personas` (`()`) |
| `SchedulerConfig` | `schedule_yaml`, `state_dir`, `timezone` | `salt` (`""`) |
| `SkillConfig` | - | `passthrough_env` (`()`), `provided_capabilities` (`None`), `notify_requires_skip` (`True`), `capability_tools` (`{}`), `named_commands` (`{}`). Set with `set_skill_config(...)`; read with `get_skill_config()` |
| `NotesCommitConfig` | - | `subject_prefix` (`"notes"`), `pre_commit` (`()`). Enable with `set_notes_commit_config(...)`; read with `get_notes_commit_config()`. See [Notes commit](#notes-commit) |
| `ConversationConfig` | `queue_dir`, `sessions_dir`, `ledger_dir`, `thread_index_dir`, `thread_persona_path` | `posts_dir` (`None`), `audit_path` (`None`), `stale_after_sec` (`3600`), `max_queued` (`20`), `cleanup_ttl_days` (`14`), `thread_persona_ttl_days` (`30`) |
| `HostRoots` | `notes`, `host` | - (set with `set_host_roots(...)`; read with `get_host_roots()`, which returns `None` when not set) |

The number fields of `MemoryConfig` and `ConversationConfig` must be 0 or greater (or `None` where the field allows it); a negative value raises `ConfigError` when the config is built.

`DEFAULT_WEIGHT_MAP` maps `Background`, `Values`, `Reaction patterns`, and `Tone` to `heavy`, `Output format` to `reference`, and `Light` to `light`. Its `get` also resolves alias keys through the current `LanguagePack.persona_section_aliases`.

`dream_engine` and `dream_model` choose the LLM for the `memory_dream` action. An empty `dream_engine` means `system_default_engine()`; an empty `dream_model` means the engine's default model. The action is registered only when `use_dream_summary` is true.

### Memory files

`<memory dir>` is `MemoryConfig.chat_memory_dir`, or `<chat_dir>/memory` when it is not set. `<persona>` is the persona file stem.

| Name pattern | Directory | Written by | In git |
|---|---|---|---|
| `<persona>.jsonl` | `<memory dir>` | `memory_file_path`, flat layout | Yes: episodic memory |
| `<persona>/episodes.jsonl` | `<memory dir>` | `memory_file_path` when `<memory dir>/<persona>/` exists | Yes: episodic memory |
| `<persona>/episodes/YYYY-MM.jsonl` | `<memory dir>` | `archive_episodes` | Yes: archived episodes |
| `<persona>/semantic.jsonl` | `<memory dir>` | `SemanticStore` | Yes: semantic memory |
| `.memory-format.json` | `<memory dir>` | `require_store_version`, for a new store | Yes: format marker |
| `.reflect-state.json` | `<memory dir>` | `memory_reflect` scheduler action | Your choice: progress of reflection |
| `.chroma/<persona>/` | `<memory dir>` | search index; only when `chromadb` is importable | No: rebuildable index |
| `.lock-memory-<persona>` | `chat_dir` and `<memory dir>` | `persona_memory_lock` (`append_memory_entry` writes in `chat_dir`, `SemanticStore` in the memory store directory); stays after release | No: holds no data |
| `.<file name>.<random>.tmp` | beside the file being replaced | `ghdag.io.atomic_write_text`; left only if the process dies during the write | No: temporary |
| `<file name>.unreadable.jsonl` | beside the migrated file, or beside `ConversationConfig.thread_persona_path` | `mltgnt memory migrate --skip-unreadable`; `thread_persona_store.load`, for lines it drops | Your choice: lines that could not be read |
| `dream.json` | `<persona dir>/<dream_dir_name>/` | `write_dream`; `<persona dir>` is the directory the caller passes, and `mltgnt memory dream` uses `<--chat-dir>/<persona>` | Yes: dream summary |
| `<store>.bak-v1-<YYYYmmddHHMMSS>` | next to the `--chat-dir` directory | `mltgnt memory migrate`, a copy of the whole store before any file is rewritten | Your choice: backup |

If you keep these directories in git, ignore the lock files, the temporary files and the search index. The lock files hold no data, so ignoring them loses nothing:

```
.lock-memory-*
.*.tmp
.chroma/
```

### Notes commit

Notes commits are off by default. Enable them once at startup with `set_host_roots(HostRoots(notes=..., host=...))` and `set_notes_commit_config(NotesCommitConfig(...))`; `set_notes_commit_config(None)` turns them off. `notes` and `host` must be existing directories that differ and do not contain one another, and a second `set_host_roots` call with different roots fails (otherwise `ConfigError`).
Two call sites share one commit path; if nothing changed, no commit is made:
- **Conversation turns** (`PersonaTurnHandler.handle`): commit the notes-tree paths that became dirty during the turn, except the persona memory directory (ghdag's `memory` sink commits it). Subject: `<subject_prefix>: turn <persona> <first 12 chars of conversation id> (<n> files)`.
- **Skills with `${NOTES_ROOT}/` writes** (`run_skill`): after the skill finishes (success, skipped, or error), commit changed paths that match `side_effects.writes` lines starting with `${NOTES_ROOT}/`. Subject: `<subject_prefix>: skill <skill> job <job id> (<n> files)`.
Matching strips the `${NOTES_ROOT}/` prefix and uses `fnmatch` (a trailing `/` is a directory prefix), so write globs such as `${NOTES_ROOT}/diary/*.md`, not `diary/YYYY-MM-DD.md`.
Commits use `git add -A -- <paths>` then `git commit --only -- <paths>`. mltgnt does not `push`, `fetch`, `pull`, or `rebase`. Failures are logged as warnings and never raised; a notes root that is not a git repository is skipped.
`pre_commit` holds argv tuples run before each commit as `[*argv, *paths]`, with the host root as working directory and `MLTGNT_NOTES_DIR=<notes root>` in the environment. A command times out after 60 seconds, and its exit code does not block the commit. A path a hook restores to its pre-turn state is omitted from the commit.
Invalid settings raise `ConfigError` with code `NOTES_COMMIT_CONFIG_INVALID`: blank `subject_prefix`, a `pre_commit` entry that is a bare string, or an empty argv tuple.

```python
from mltgnt.config import HostRoots, NotesCommitConfig, set_host_roots, set_notes_commit_config

set_host_roots(HostRoots(notes=..., host=...))
set_notes_commit_config(NotesCommitConfig(pre_commit=(("python3", "-m", "example_guard"),)))
```

### Media settings

`MediaConfig` (import from `mltgnt.media`) is a frozen dataclass that each medium subclasses.

| Field | Default | Meaning |
|-------|---------|---------|
| `state_dir` | required | Medium state directory |
| `pending_dir` | required | Pending records for delegated tasks |
| `events_dir` | required | Not read by mltgnt |
| `language` | `get_language_pack()` when the config is built | `LanguagePack` for words, labels, and messages |
| `progress_min_interval_sec` | `5.0` | Not read by mltgnt; must be 0 or greater |

| Subclass (import from) | Extra fields (default) |
|------------------------|------------------------|
| `SlackMediaConfig` (`mltgnt.media.slack.config`) | `bot_token_env` (`"SLACK_BOT_TOKEN"`), `app_token_env` (`"SLACK_APP_TOKEN"`), `status_reactions` (`DEFAULT_STATUS_REACTIONS`), `chunk_max_chars` (`3000`, must be positive) |
| `WebChatMediaConfig` (`mltgnt.media.webchat.config`) | `store_dir` (required, keyword-only), `host` (`"127.0.0.1"`), `port` (`8765`), `space_id` (`"webchat"`), `assets_dir` (`None`), `avatars` (`{}`; author -> file under `assets_dir` or an `http(s)://` URL), `display_names` (`{}`; author -> name. The browser user posts as `"user"`), `channel_name` (`"general"`), `channel_slug` (`"general"`; URL segment under `/c/<slug>/`), `files_dir` (`None` = `<store_dir>/../files`), `max_upload_bytes` (20 MiB), `push` (`WebPushConfig()`), `pwa_icon_192` / `pwa_icon_512` (`None`; basename under `assets_dir`), `header_meters_url` (`None`; same-origin absolute path such as `/meters.json`, see below), `channels` (`()`; tuple of `WebChatChannel`. Additional channel `space_id` is `<space_id>.<slug>`; default `store_dir` is `<store_dir>/../channels/<slug>`) |
| `WebPushConfig` (`mltgnt.media.webchat.config`) | `enabled` (`False`), `vapid_public_key` / `vapid_private_key` (`None`), `vapid_subject` (`"mailto:admin@example.invalid"`), `body_text` (fixed notification body; message text is never sent). Requires `pip install mltgnt[webchat-push]` and a valid subject (`mailto:` or `https://`) for `push_enabled` |
| `HubMediaConfig` (`mltgnt.media.hub.config`) | `hub_url`, `host_id`, `token_env`, `rooms` (all required, keyword-only; each room a name or `{"name": ..., "auto_reply": bool}`, `auto_reply` defaults to `True`), `no_reply_rooms` (`frozenset()`; derived from `rooms`), `cursor_dir` (`None`), `poll_interval_sec` (`2.0`), `space_prefix` (`"hub."`), `guard` (`GuardConfig()`), `outbound_filter` (`None`) |

#### WebChat header meters

When `header_meters_url` is set, the UI fetches it from the same origin with `cache: "no-store"` and expects JSON like this (`used` is clamped to 0–1; `resets_at`, `window_seconds` and `badges` are optional):

```json
{"fetched_at": "2026-11-05T12:21:00+09:00",
 "groups": [{"name": "Example", "meters": [{"name": "weekly", "used": 0.41, "resets_at": "2026-11-08T04:00:00+09:00", "window_seconds": 604800}]}],
 "badges": [{"text": "AC 71%", "title": "battery"}]}
```

Invalid JSON, HTTP errors, or malformed payloads hide the meter region and leave chat unaffected.

### LanguagePack

`mltgnt.config.language.LanguagePack` is a frozen dataclass that holds locale vocabulary. `EN` is the only pack that ships with mltgnt and the default; import it with `from mltgnt.config.language import EN`. Functions that take `pack=None`, and configs that leave out `language`, use the current pack from `get_language_pack()`.

Setting `chat_approval_action_line` or `chat_approval_action_payload_line` to an empty string leaves that line out of the approval question; when every line is left out, the question is the reply, the heading and the choices. The declarations still run on approval.

To use another locale, define your own `LanguagePack` and call `set_language_pack(pack)` once at startup, before you build any `MediaConfig` or `PersonaConfig`. Passing anything other than a `LanguagePack` raises `TypeError`.

| Group | Fields | Used by |
|-------|--------|---------|
| Persona text | `compress_prompt_template`, `v21_required_sections`, `v21_example_section`, `meta_header_needles`, `dedupe_opener_re`, `persona_cut_re`, `persona_end_re`, `exclude_stems` | `mltgnt.persona`, persona listing |
| Persona headings | `persona_section_aliases` (default `{}`) | Maps localized headings to canonical English names. Used by the persona loader, section validation, light/heavy extraction, `extract_triage_section`, `DEFAULT_WEIGHT_MAP`, and the `PersonaConfig.section_aliases` default |
| Conversation | `cancel_words`, `composite_header`, `composite_cancel_suffix`, `attachments_heading`, `attachment_line`, `attachment_unreadable_line` | `mltgnt.conversation.thread_queue`, `mltgnt.agent.persona_turn`, `mltgnt.config.language.is_cancel_request` (re-exported as `mltgnt.media.is_cancel_request`) |
| Media | `approval_words` | Patrol approval replies via `mltgnt.config.language.is_approval`; a reply approves only when it consists of approval words (and the approval id), so "not ok" and "ok?" do not |
| Memory tools | `memory_core_heading`, `memory_thread_tail_heading`, `memory_recent_heading` | `mltgnt.memory.context` |
| Prompts | `patrol_approval_hint`, `patrol_ask_text`, `patrol_ask_approve_label`; `ask_option_line`, `ask_cancel_label`, `ask_answered_line`, `ask_expired_line`, `ask_unsupported_text`; `chat_approval_heading`, `chat_approval_action_line`, `chat_approval_action_payload_line`, `chat_approval_approve_label`, `chat_approval_unsupported_line`, `chat_approval_done_line`, `chat_approval_follow_up_text`, `chat_approval_follow_up_line`, `chat_approval_failed_line`, `chat_approval_missing_line`, `chat_approval_changed_line`, `chat_approval_unreadable_text`, `chat_approval_interrupted_line`, `chat_approval_resume_expired_line`; `turn_interrupted_text` | `mltgnt.scheduler.actions.patrol`; `mltgnt.ask.service`; `mltgnt.skill.chat_approval`; `mltgnt.media._core.bridge` |
| Not read by mltgnt | `work_request_markers`, `create_request_markers`, `deferred_patterns`, `remember_trigger_words`, `forget_trigger_words`, `phase1_meta_prefixes`, `phase1_meta_markers`, `status_labels`, `enqueue_failed_text`, `progress_line_pattern` | Not read by mltgnt |

The first ten fields in the dataclass (`work_request_markers` through `exclude_stems`) are required. All other fields have English defaults or empty defaults.

### Scheduler jobs

The schedule YAML is a mapping whose only key is `jobs` (a list of jobs); `mltgnt schema show schedule` prints its JSON Schema. The scheduler path may also be a directory: its direct `*.yaml` files (file name order, no subdirectories) each have this shape and are joined into one job list.

Every value must have the type in the schema. An explicit `null` raises `SCHEDULE_INVALID`: leave the key out to get the default. `jobs` itself must be a list (`jobs: []` for none); a file without a `jobs` key has no jobs. `interval_minutes` and `timeout_seconds` are whole numbers (not `true`, not fractions; a quoted integer such as `"30"` is accepted).

| Key | Default | Rule |
|-----|---------|------|
| `id`, `mode`, `action` | required | `id` must be unique across the whole schedule, otherwise `SCHEDULE_INVALID`. `mode`: `scheduled` (needs `every_day_at`), `interval` (needs `interval_minutes > 0`), `fuzzy_window` (needs `window_start` and `window_end`; overnight windows are rejected), `chained` (runs once every `depends_on` job is done) |
| `notify`, `notify_silent` | `silent`, `false` | `silent` or `post` (sends to `space`, else the scheduler's channel); `notify_silent` must be a bool and adds `silent: True` to posts |
| `timezone`, `enabled`, `persona`, `space` | scheduler time zone, `true`, none, none | IANA name; `enabled` must be a bool (`true` or `false`); `space` is the post channel and needs `notify: post` |
| `daily_thread` | none | Non-empty group name; needs `notify: post`. The first post of the day per group and space becomes the parent, later posts that day reply to it. The day is the date in the job's time zone; a post that already has a thread keeps it |
| `every_day_at`, `window_start`, `window_end`, `interval_minutes` | none | `HH:MM`; minutes for `interval_minutes` |
| `every_week_on` | none | One day name (`monday` to `sunday`) or a list of them; only for `scheduled` and `fuzzy_window` |
| `fuzzy_method`, `on_window_missed` | `hash`, `notify` | `hash` or `random`; `notify`, `silent`, or `mark_done`. `on_window_missed` also applies to a `scheduled` job whose minute passed without a start (the scheduler was down, a tick was late, or the job was held back by a pending dependency or a running earlier run): the scheduler writes `missed/<id>_<date>.flag`, logs a warning and does not run the job late. Nothing is reported for the first start, a new job, a job whose `every_day_at` or `timezone` changed, or a date more than 24 hours back |
| `action_args`, `timeout_seconds`, `memory` | `{}`, `600`, `false` | Mapping; wait timeout (`action_args.timeout_seconds` wins); `memory` records results to persona memory; a skill declaration with `memory: true` replaces the recorded text with its payload |
| `depends_on`, `on_chain_failure` | `[]`, `abort_notify` | `depends_on` must be a list of upstream job ids; each id must name an enabled job of the same schedule (any file of a schedule directory), otherwise loading raises `SCHEDULE_INVALID`. `on_chain_failure` must be `abort_notify` (posts a chain failure notice) or `silent` (does not); other values raise `SCHEDULE_INVALID` |
| `chain_every_run` | `false` | Needs `mode: chained` and `depends_on`; fires after every successful upstream run and passes its body as `upstream_output` |

The scheduler keeps dated state in `done/`, `planned/`, `missed/`, `failed/`, `skipped/` and `daily_thread/` (`<group>_<YYYY-MM-DD>.json`, group percent-encoded) under `state_dir`, and deletes those files after `state_keep_days` (default `30`). Each job's `running/<job_id>.json` names the owner process by pid and a per-process token, so a marker left by an earlier process with the same pid (for example after a container restart) does not block the job. At start, the marker of a run that was killed is settled: an error is logged, one failure notice with code `PROCESS_ENDED` is posted (by the job's `notify` rule), and a job that writes daily marks gets a `failed/` mark under the date of that run unless it had already written a mark; `interval`, `chain_every_run` and `run_once` runs write no `failed/` mark. `known/<job_id>.json` records when the scheduler first saw a job with its current `every_day_at` and `timezone` (it is not dated and not pruned). A dependent looks for the upstream mark under the date the upstream wrote it, which can differ from its own date when the zones differ or the upstream run crossed midnight; one upstream run serves one run of the dependent. A report that could not be posted is kept as plain text in `unsent/` (`<job_id>_<random>_<YYYY-MM-DD>.txt`) and is pruned the same way; the scheduler never reads it back. The `turn` action returns a failed outcome (code from `TurnResult.error`, or `FAILED` if `Outcome` rejects it) when the turn failed, so the job gets a `failed/` mark and its dependents do not run. When the client returns `None` for the report of a `notify: post` job, the job is settled as failed with `POST_FAILED` (no `done/` mark, dependents and `chain_every_run` do not run), the text is kept in `unsent/`, and one failure notice is tried.

Built-in actions: `noop`, `skill` and `patrol` always; `memory_dream` when `memory_config.use_dream_summary` is true; `memory_reflect` when `memory_config.chat_memory_dir` is set; `turn` when `turn_handler` is given. Any other `action` name fails at load with `ScheduleConfigError`; for application work, write a script-only skill and run it with `action: skill`.

`skill` action_args:

| Key | Default | Effect |
|-----|---------|--------|
| `skill`, `persona` | required | Skill name and persona name |
| `argv` | `[]` | Joined into `$ARGUMENTS`; without a placeholder, LLM skills get an `## Arguments` section. Upstream output is appended for LLM skills; script skills get its path in `MLTGNT_UPSTREAM_FILE` |
| `engine`, `model`, `permission` | persona frontmatter, same, `null` | LLM engine and model; ghdag permission. Without `permission`, the job gets the commands of the persona's listed skills plus the skill it runs (key absent = all skills; `skills: []` = only the skill it runs; a non-empty list = those plus the running skill) |
| `task_timeout_sec`, `enable_fanout` | `null`, `false` | Positive seconds as the ghdag task limit (invalid values ignored with a warning); `enable_fanout` appends `fanout_prompt_suffix` so the engine may return a reply block with `children` |
| `knowledge_count`, `memory_max_bytes`, `memory_exclude_source_tags` | `0`, `0`, `null` | Opt-in context from skill knowledge files and persona memory |
| `persona_weight` | `null` | `light` sends only the persona's `## Light` section (other sections, including headings not in `weight_map`, are left out). Without a `Light` section (or an empty one) the default persona text is used and a warning is logged. Any other value, `light` without `persona`, or `light` on a script skill ends with `USAGE_ERROR` before the LLM call |
| `enforce_status_markers` | `true` | P3/P4 violations become `CONTRACT_VIOLATION`; LLM skills get at most one repair prompt that may change only the status word, script skills get none. `false` skips the check |

`patrol` action_args:

| Key | Default | Effect |
|-----|---------|--------|
| `observe_skill`, `speak_skill` | required | `run`-type skill that prints the observation JSON; non-`run` skill that writes the post |
| `quiet` | see right | Keys: `active_hours` `[7, 23]`, `active_weekdays` 1-7 (all), `after_user_min` `30`, `between_posts_min` `120`, `daily_cap` `3`, `per_target_daily_cap` `2`, `speak_windows` `["13:00", "17:00", "21:00"]`, `speak_window_minutes` `30`, `text_max_chars` `400`; unknown keys give `USAGE_ERROR` |
| `approvers` | unset (anyone in the space can approve or cancel) | List of author ids allowed to approve or cancel an `approval: true` action, by stamp or by text reply; same form as `MediaEvent.author` (for Slack, user ids such as `U012ABCDEF`). Must be a non-empty list of non-blank strings, else `SCHEDULE_INVALID` at load. Without it the scheduler logs one warning per job at the first reload |
| `cover_all`, `engine`, `model`, `permission` | `false`, unset, unset, `text_only` | `cover_all`: the speak reply must target every eligible candidate; `engine`, `model`, `permission`: speak skill only; other keys (such as `persona`) go to both skills |

| Outcome | Daily state | Post | Memory | Downstream |
|---------|-------------|------|--------|------------|
| `ok` | done | body when non-empty | recorded | `depends_on` runs; `chain_every_run` gets the body |
| `skipped` | skipped | no | not recorded | marked skipped; `chain_every_run` not fired |
| `failed` | failed (first 400 chars of `detail`) | `code` and last 400 chars of `detail` | recorded | marked failed; `chain_every_run` not fired |

`interval` and `chain_every_run` jobs write no daily state, post only when `notify` is not `silent`, and record memory only with `memory: true` and a `persona`.
Failure codes: `USAGE_ERROR`, `CONTRACT_VIOLATION`, `DECLARATION_FAILED`, `UNHANDLED_EXCEPTION`, `COMMAND_TOOL_ROUNDS_EXCEEDED`, `POST_FAILED`, `DREAM_FAILED`, `DREAM_INVALID`, `REFLECT_FAILED`, and from `skill`: `TIMEOUT`, `FAILED_EXIT`, `EMPTY_RESULT`, `ENGINE_ERROR`, `REJECTED`, `OTHER`, `INVALID_STATE`. Skip codes: `SKIPPED`, `REQUIRES_UNMET`.

Patrol observation (`mltgnt.patrol.rules.Observation`):

| Key | Type | Note |
|-----|------|------|
| `busy`, `candidates` | bool, list | required |
| `last_user_at`, `context` | ISO 8601 with timezone or `null`, object | optional; `context` goes to the speak skill |
| candidate `id`, `signature`, `urgent`, `title`, `detail` | non-empty unique string, non-empty string, bool, string, object | first three required; `urgent` skips `busy`, the recent user activity rule (`after_user_min`), the spacing between posts (`between_posts_min`), `daily_cap` and the speak window; `per_target_daily_cap`, acknowledged targets and targets held by an approval still apply |

```
observe_skill prints: {"busy": false, "last_user_at": null, "context": {}, "candidates": [{"id": "inbox-3", "signature": "v1", "urgent": false, "title": "Unread mail", "detail": {}}]}
speak_skill replies:  PATROL_TARGETS: ["inbox-3"] / newline / post text   (PATROL_TARGETS: [] with no text stays silent)
```

A run outside `active_hours` / `active_weekdays` only writes an audit line; otherwise it observes, applies `mltgnt.patrol.rules.decide`, and speaks. An invalid reply is retried once with `PATROL_VIOLATION: <code>` appended (two invalid replies end `ok` with reason `reply_invalid`); when the speak skill itself fails (for example `ENGINE_ERROR`), the job fails with that code and the record has reason `speak_error` with the code and detail; every decision appends a line to `<repo_root>/jobs/audit.jsonl`.
When a user replies to a patrol post, the host calls `mltgnt.patrol.ack_reply(state_dir, job_id, space, thread, now, *, text=None, author=None)`; it acknowledges that post's targets until the end of `active_hours` and returns their ids.
A speak reply with an `approval: true` declaration is stored as pending; pass the user's reply as `text` to approve or cancel it (only a reply made of approval words, with or without the approval id, approves; a question or a longer sentence leaves it pending; when the job sets `action_args.approvers`, only a reply whose `author` is listed counts, and a reply with another or no `author` leaves it pending), or register `mltgnt.patrol.asks.patrol_reaction_hook(state_dir, client)` on `HookRegistry.on_reaction` for stamp answers.

```yaml
jobs:
  - {id: health-check, mode: interval, interval_minutes: 30, action: skill, action_args: {skill: health-check}}
  - id: health-followup
    mode: chained
    depends_on: [health-check]
    chain_every_run: true
    action: skill
    action_args: {skill: triage-health, persona: guide, task_timeout_sec: 900}
```

## CLI Reference

`mltgnt` with no subcommand prints help and exits `0`. An unknown option or a missing required argument prints `error[USAGE_INVALID]: <message>` and `hint: run '<command> --help'` on stderr (no usage text) and exits `2` (`_ContractParser.error` in `src/mltgnt/cli/main.py`). Every `MltgntError` is printed as `error[<CODE>]: <message>` (plus `hint:` when set) on stderr. With `--json`, the four commands that take it also print one line on stdout for an error: `{"error": {"code": "<CODE>", "message": "<message>", "hint": "<hint or null>"}}`; nothing else goes to stdout, and the stderr lines and exit codes stay the same.

| Command | Purpose |
|---------|---------|
| `mltgnt run` | Start host-provided daemon components under a PID lock until SIGINT or SIGTERM |
| `mltgnt schedule run-once` | Run one scheduled job once, the way the scheduler runs it, without writing daemon state; refuses a job that is already running |
| `mltgnt memory dream show` | Print `<chat-dir>/<persona>/memory/dream.json` as `=== <category> (source_entries: N) ===` sections |
| `mltgnt memory dream forget` | Delete one category from a persona's dream summary |
| `mltgnt memory migrate` | Migrate episodic and semantic JSONL under `--chat-dir` to the current storage format and remove legacy tool-trace paragraphs from episodes (also in a store that is already current) |
| `mltgnt conversation migrate` | Rename queue, session and thread-index entries to reversible storage keys |
| `mltgnt hub serve` | Run the hub relay server from a YAML config (`hub` extra) |
| `mltgnt skill lint` | Validate `SKILL.md` files under a skills tree |
| `mltgnt skill explain` | Parse a result file against a skill's declarations and print JSON (`body`, `status`, `declarations`, `violations`) |
| `mltgnt skill fence` | Check host code against the skill fence ledger |
| `mltgnt skill import-fence` | Check which host modules skill scripts import |
| `mltgnt skill portable` | Report each skill's portability stage and findings |
| `mltgnt skill catalog` | Print a markdown table of skills read from git history at a revision |
| `mltgnt persona fence` | Check host code against the persona fence ledger |
| `mltgnt schema show` | Print a bundled JSON Schema |

#### Arguments

`(repeatable)` options may be given more than once. Arguments without a default are required unless marked optional.

| Command | Arguments |
|---------|-----------|
| `run` | `--components MODULE:FUNCTION` (factory returning `DaemonComponent` objects, for example `myhost.daemon:components`); `--pid-file PATH` (default `/tmp/mltgnt_daemon.pid`) |
| `schedule run-once` | `job_id`; `--scheduler MODULE:FUNCTION` (factory returning an unstarted `PersonaScheduler`); `--notify` (optional, post notifications); `--chain` (optional, also run chain_every_run dependents and wait for them); `--json` (optional, one JSON object on stdout) |
| `memory dream show` | `persona`; `--chat-dir PATH` (parent of the persona directories). Without a summary it prints a notice. Code `DREAM_INVALID` |
| `memory dream forget` | `persona`; `--category NAME`; `--chat-dir PATH`. Codes `DREAM_NOT_FOUND`, `DREAM_CATEGORY_NOT_FOUND`, `DREAM_INVALID` |
| `memory migrate` | `--chat-dir PATH`; `--timezone NAME` (IANA zone for timestamps stored without one); `--dry-run` (optional); `--skip-unreadable` (optional, move unreadable lines to `<file>.unreadable.jsonl`). Stop every process that writes to the store before running `mltgnt memory migrate`; a record appended while a file is being rewritten is lost. |
| `conversation migrate` | `--queue-dir PATH`; `--sessions-dir PATH`; `--thread-index-dir PATH`; `--dry-run` (optional) |
| `hub serve` | `config` (hub server YAML; `mltgnt schema show hub-server-config` lists the keys) |
| `skill lint` | `skills_dir`; `--all` (optional); `--json` (optional) |
| `skill explain` | `skill_dir`; `--result PATH` |
| `skill fence` | `skills_dir`; `--ledger PATH`; `--code PATH` (repeatable); `--json` (optional) |
| `skill import-fence` | `skills_dir`; `--tools PATH`; `--ledger PATH`; `--package NAME` (repeatable) |
| `skill portable` | `skills_dir`; `--ledger PATH`; `--package NAME` (repeatable); `--root-env NAME` (repeatable, optional); `--json` (optional) |
| `skill catalog` | `skills_dir` (relative to `--repo`); `--repo PATH` (default `.`); `--rev REV` (default `HEAD`); `--issue-repo OWNER/REPO` (optional); `--titles PATH` (optional, JSON map `OWNER/REPO#N` to title); `--out PATH` (optional, default stdout) |
| `persona fence` | `persona_dir`; `--ledger PATH`; `--code PATH` (repeatable) |
| `schema show` | `NAME`: `skill-frontmatter`, `hub-server-config`, `persona-frontmatter` or `schedule` |

`skill lint` prints one line per finding as `<SKILL.md>: <severity>: <code>: <message>`, where severity is `error`, `warning` or `note`. By default only `error` and `warning` lines are shown; `--all` adds `note` lines (rule V13). V13 is suppressed only without `--all`. `--json` prints the findings as a JSON array; each row has the keys `skill`, `code`, `severity`, `path`, `message` and `hint`. `skill` follows the directory passed on the command line for every finding (also for the tree-wide rules V18 and V19), and every rule-table finding and every `LOAD` finding has a hint.


#### Exit codes

| Exit code | Meaning | Commands |
|-----------|---------|----------|
| `0` | Success, normal shutdown, or nothing to report | all |
| `1` | Findings reported (`skill lint` errors, `skill fence`, `skill import-fence`, `skill portable`, `persona fence`) | those commands |
| `1` | Migration stopped (`memory migrate` without `--dry-run`), or unreadable entries or key collisions (`conversation migrate`) | `memory migrate`, `conversation migrate` |
| `1` | Any `MltgntError` other than `ConfigError` and `DependencyError` (for example `DREAM_NOT_FOUND`, `DREAM_INVALID`, `MEMORY_STORE_NOT_FOUND`, `SCHEDULE_JOB_NOT_FOUND`) | all |
| `1` | Job outcome `ok` with status `ALREADY_APPLIED` | `schedule run-once` |
| `2` | `ConfigError` (`CONFIG_INVALID`): malformed or unimportable `--components` / `--scheduler`, non-IANA `--timezone`, unreadable `--titles`, bad YAML, no `SKILL.md` found (`skill lint`), unreadable or unwritable store directory (`CONVERSATION_STORE_READ_FAILED`, `CONVERSATION_STORE_WRITE_FAILED`) | all |
| `2` | `USAGE_INVALID` (see above) | all |
| `2` | Job outcome `failed` with code `INVALID_STATE` | `schedule run-once` |
| `3` | `DependencyError`: PID lock held, `hub` extra not installed, catalog build failure (`--repo` not a git work tree, `--rev` or `SKILLS_DIR` missing) | `run`, `hub serve`, `skill catalog` |
| `3` | Job outcome `failed` with code `CONTRACT_VIOLATION` | `schedule run-once` |
| `0` | Job outcome `ok` (other than `ALREADY_APPLIED`) or `skipped` | `schedule run-once` |
| `64` | Any other `failed` job outcome (`exit_code_for_outcome` in `src/mltgnt/scheduler/runner.py`) | `schedule run-once` |

## Public API

Each `| Module | Names |` table lists the supported names of its module. The `| Module | Internal names |` table lists names that are in `__all__` only because other mltgnt modules import them; they are not supported and may change in any minor release. For every module, the two tables together list exactly its `__all__`. Import every name from the module it is listed under. Signatures come from `inspect.signature`, dataclass fields from `dataclasses.fields`.

### Top level and `mltgnt.agent`

`mltgnt.__all__` is empty; `mltgnt.__version__` (`str`) is the installed distribution version (`"0.0.0"` without package metadata).

`mltgnt.agent.__all__` is empty.

`mltgnt.agent.persona_turn` (not in `mltgnt.agent.__all__`) holds `PersonaTurnConfig`, `PersonaTurnHandler` and `RewriteRequest` (`addendum`, `fallback`, `then=None`):

```text
PersonaTurnConfig(persona_dir, jobs_dir, exec_done_dir, memory=None, timeout_sec=300, history_turns=20,
    core_max_bytes=4096, thread_tail_entries=0, recent_scope="thread", recent_hours=48, recent_entries=12,
    recent_per_thread_entries=4, permission=None, max_rewrites=0, core_heading=None, thread_tail_heading=None,
    recent_heading=None, session_mode="fresh", session_idle_max_sec=3300, session_turns_max=8,
    persona=None, persona_by_space={})   # recent_scope: "thread" | "peer" | "persona"; session_mode: "fresh" | "resume"
PersonaTurnHandler(config, *, instruction=None, extend_prompt=None, postprocess=None,
    on_error=None, resolve_space=None,
    now=None, event_receivers=(), turn_context_skills=None)
```

`PersonaTurnHandler` adds the `turn_context` text of the skills the persona may use (see [`mltgnt.skill.declarations`](#mltgntskilldeclarations)), in skill name order, before the `extend_prompt` text, on fresh and resumed turns. The commands run once per turn, including a resumed turn that falls back to a fresh prompt. `turn_context_skills` limits the skills further: `None` applies the persona rule only; a collection of names is intersected with the persona rule (a persona without a `skills` key allows all, so the collection alone applies); an empty collection means no command runs. A persona with `skills: []` allows no skill, so no turn context command runs whatever `turn_context_skills` holds. A plain `str` raises `ConfigError`.

Normally leave `PersonaTurnConfig.permission` unset. Each chat turn then gets a permission built from the declarations of the skills the persona may use (all skills when the persona has no `skills` key; none when it has `skills: []`) and, for engines without a native tool list, the skill commands through the `mltgnt-tool` block; a persona with `skills: []` gets no skill command in the permission and in the `mltgnt-tool` block. This needs the host roots to be configured; without them no permission is built. Pass `permission` only when the host must restrict the tools for one chat entry point in a way the skill declarations cannot express. A passed value is used as is: the permission built from the skill declarations is not used, the two are not merged, and the skill commands are not offered through the `mltgnt-tool` block either.

### `mltgnt.ask`, `mltgnt.bridges`, `mltgnt.daemon`

| Module | Names |
|--------|-------|
| `mltgnt.ask` | `Ask`, `AskOption` (`key`, `label`), `AskStatus`, `AskStore(directory)`, `AskStoreError`, `AskInputError`, `AskReceiver`, `post_ask(client, store, *, space, thread, text, options, now, expires_at, audience=(), payload=None, language=None, extra=None) -> Ask \| None`, `answer_from_reaction(reaction, *, client, store, receivers, now, language=None) -> Ask \| None`, `expire_asks(*, client, store, receivers, now, language=None) -> tuple[Ask, ...]` |
| `mltgnt.bridges` | `ghdag_bridge` (submodule) |
| `mltgnt.bridges.ghdag_bridge` | `run_job(prompt, engine, model, timeout, idempotency_key, jobs_dir, exec_done_dir, correlation_id=None, parent_correlation_id=None, request_id=None, permission=None, order_builder=None, task_timeout_sec=None) -> Outcome`, `run_job_with_reply(prompt, engine, model, timeout, idempotency_key, jobs_dir, exec_done_dir, correlation_id=None, parent_correlation_id=None, request_id=None, permission=None, order_builder=None, task_timeout_sec=None, env_passthrough=(), skip_if_paused=False) -> tuple[Outcome, Any \| None]` (same arguments as `run_job` plus `env_passthrough`, `skip_if_paused`; returns `(Outcome, reply)`), `strip_reply_block(text) -> str` |
| `mltgnt.bridges.permission` | `persona_permission(engine, skills, persona_skills) -> Permission` (`persona_skills=None` = all skills, an empty collection = none; always builds the permission from the `skills` passed in, never reads host roots; raises `MltgntError` code `PERMISSION_ENGINE_UNSUPPORTED` for an engine without assembled-permission support), `assemble_job_permission_if_roots(engine, skills, persona_skills) -> Permission \| None` (returns `None` when `get_host_roots()` is `None`, otherwise `persona_permission(...)` with the same arguments, so the same rules and error apply) |
| `mltgnt.daemon` | `DaemonComponent` (Protocol; run components with `mltgnt run`), `DaemonRunner(*, pid_file, components, logger=None)` (`run()` takes the PID lock, starts the components and stops them on `SIGTERM`/`SIGINT`; `stop()`) |

Use `persona_permission` when the application passes its own skills and always wants a permission. Use `assemble_job_permission_if_roots` when the application wants the same behavior as mltgnt's own chat turns and scheduled skill jobs (no permission without host roots). `Permission` is `ghdag.llm.Permission`.

### `mltgnt.persona`, `mltgnt.routing`, `mltgnt.interfaces`, `mltgnt.config`, `mltgnt.conversation`

| Module | Names |
|--------|-------|
| `mltgnt.persona` | `Persona` (`name`, `fm`, `sections`, `body`, `path`, `weight_map`, ...), `PersonaValidationError`, `check_persona_fence(persona_dir, ledger, code_paths, *, ledger_ref=None, code_refs=None) -> list[str]`, `list_personas(persona_dir, exclude_stems=None) -> list[str]`, `load_persona(name, *, persona_dir=None, config=None) -> Persona`, `run_persona_prompt(persona_name, prompt, persona_dir=None, timeout=120, memory=None) -> str` |
| `mltgnt.persona.frontmatter` | `split_yaml_frontmatter(text) -> tuple[dict[str, Any] \| None, str]` (`({}, text)` when there is no frontmatter or it is not a mapping, `(None, body)` when the YAML does not parse, `(mapping, body)` otherwise) |
| `mltgnt.routing` | `SpacePersonaEntry` (`name`, `role`, `nickname`), `load_channel_persona_map(persona_loader) -> dict[str, list[SpacePersonaEntry]]` |
| `mltgnt.routing.channel_router` | `find_observers_in_space(space_id, responding_persona, persona_map) -> list[str]`, `resolve_persona(text, *, space_id, conversation_id, persona_map, pinned_personas) -> str \| None` (`persona_map` is the result of `load_channel_persona_map`) |
| `mltgnt.interfaces` | `PersonaProtocol` (structural persona type) |
| `mltgnt.interfaces.media` | `Status` (`RECEIVED`, `WORKING`, `DONE`, `FAILED`, `CANCELLED`), `MediaClient` (`post(text, space, thread=None, *, extra=None) -> str \| None`, `update`, `set_status`, `upload`, `react`; failures return `None` or `False`), `adapt_client(obj) -> MediaClient` (objects with `post` are returned unchanged) |
| `mltgnt.interfaces.events` | `EventReceiver`, `RunEvent` (`kind`, `phase`, `run_id`, `conversation_id`, `persona`, `at`, `text=""`, `code=None`, `jobs_dir=None`, `job_id=None`), `emit_event(receivers, event) -> None` |
| `mltgnt.interfaces.hub` | `HubAddress` (`host`, `persona`), `HubDisplay` (`name`, `icon_url`), `HubMessage`, `HubTransport`, `format_author(address)`, `parse_author(author)`, `split_sender_prefix(text)`, `HubRevision` (`kind` `"update"` \| `"status"`, `text=None`, `status=None`; `to_patch_body()`, `from_patch_body(body)`), `format_sender_prefix(address) -> str` (`"[<author>] "`, the inverse of `split_sender_prefix`), `validate_identifier(value, *, field) -> str` (raises `HubMessageError`), `HUMAN_PERSONA_AUTHOR` (`"user"`) |
| `mltgnt.interfaces.id_map` | `resolve(conversation_id) -> (space, thread)`, `resolve_message_id`, `storage_key`, `to_conversation_id(space, thread)`, `to_message_id(space, native_id)`, `conversation_id_from_storage_key(key) -> str` (inverse of `storage_key`) |
| `mltgnt.config` | `ConversationConfig`, `HostRoots`, `MemoryConfig`, `NotesCommitConfig`, `PersonaConfig`, `SchedulerConfig`, `SkillConfig`, `set_host_roots`, `set_notes_commit_config`, `set_skill_config`, `get_host_roots`, `get_notes_commit_config`, `get_skill_config`, `DEFAULT_WEIGHT_MAP`, `RECORDS_FILE_NAME` (`"mltgnt-records.jsonl"`), `default_records_path(repo_root) -> Path`, `file_lock(path, *, exclusive=True, timeout=None)` (context manager holding an advisory `flock`; `timeout=None` waits, `0` tries once; the lock file is never removed) |
| `mltgnt.config.language` | `LanguagePack`, `get_language_pack`, `set_language_pack` (see [LanguagePack](#languagepack)), `is_cancel_request(text, language=None) -> bool` (cancel word at the start of the text), `has_cancel_word(text, language=None) -> bool` (cancel word anywhere in the text), `is_approval(text, language=None) -> bool` (true only when the text is made of approval words alone: no question mark, no cancel word, nothing else left after the approval words are removed), `mentions_word(text, word) -> bool` (whole word, case-insensitive) |
| `mltgnt.conversation` | `configure(config: ConversationConfig)` (the one way to set storage paths and thresholds), `thread_queue`, `session_store`, `session_compact`, `thread_index`, `thread_persona_store` (submodules) |
| `.thread_queue` | `AdmitResult`, `admit(conversation_id, instruction, *, message_ts, author="", attachments=()) -> AdmitResult`, `read_state(conversation_id) -> dict`, `running_conversations() -> list[str]` |
| `.session_store` | `SessionRecord` (`engine`, `session_id`, `created_at`, `parent_session_id`, `is_compacted`, `summary_tokens`), `TurnSessionRecord`, `KIND_TURN`, `KIND_COMPACTED`, `append_turn(conversation_id, role, content, persona_id=None)`, `drop_turn_session`, `latest_session(conversation_id)`, `load_turn_session`, `load_turns`, `read_entries`, `save_turn_session`, `session_path`, `sessions_dir()` |
| `.session_compact` | `CompactionResult` (`before_turns`, `after_turns`, `before_chars`, `after_chars`, `summary_chars`, `personas`), `compact(conversation_id, *, dry_run=False, llm_call=None, route=None)` (`route` is a list of `(engine, model or None)` pairs tried in order; mltgnt calls ghdag and raises `DependencyError` when the call fails; `route=` with `llm_call=` raises `ConfigError`), `needs_compaction(conversation_id, *, threshold_tokens=16000) -> bool`, `configure_llm_factory(factory)` |
| `.thread_index` | `register_bot_post(conversation_id, posted_ts, uid, *, content=None, result_path=None, order_path="")` |
| `.thread_persona_store` | `load() -> dict[str, str]`, `set_persona(conversation_id, persona)`, `configure_on_set(callback)` |
| `.migrate` | `MigrateReport` (`unchanged`, `renames`, `unreadable`, `collisions`, `backups`), `migrate_stores(queue_dir, sessions_dir, thread_index_dir, *, dry_run=False) -> MigrateReport` (also run by `mltgnt conversation migrate`) |

DTOs live in `mltgnt.interfaces.types` (`ChatInput`, `ChatOutput`, `Message`) and `mltgnt.interfaces.turn` (`TurnHandler`, `TurnInput`, `TurnResult`, `Attachment`, `HistoryMessage`)

### `mltgnt.memory`

| Module | Names |
|--------|-------|
| `mltgnt.memory` | `DEFAULT_COMMIT_DEBOUNCE_SEC`, `MemoryEntry` (`ts`, `role`, `content`, `source`, `key`, `ref`, `peer`, `tool_trace`), `MemoryToolExecutor`, `append_memory_entry(config, persona_stem, role, content, timestamp=None, *, at=None, source_tag, dedupe_key=None, under_lock=False, peer=None, tool_trace=None, ref=None) -> bool`, `append_turn_episodes(config, persona_stem, *, user_text, assistant_text, space_id, thread_key, message_id, ...) -> bool`, `build_memory_context(persona_dir, *, persona_stem, space_id, thread_key, core_max_bytes=4096, thread_tail_entries=5, recent_hours=0, recent_entries=0, recent_peer=None, recent_per_thread_entries=0, ...) -> str`, `format_timestamp`, `memory_file_path`, `parse_jsonl`, `persona_memory_lock`, `read_memory_tail_text`, `serialize_entry`, `to_storage_datetime` |
| `mltgnt.memory.semantic` | `SemanticStore(path, *, persona_stem, commit_debounce_sec=None)`, `SemanticEntry`, `validate_entry`, `KINDS` (`fact`, `preference`, `commitment`, `caveat`, `self`, `reflection`) |
| `mltgnt.memory.tools` | `MEMORY_TOOL_SPECS`, `MemoryToolExecutor`, `MigrationGuardedMemoryToolExecutor`, `build_memory_gate(*, max_per_turn, max_chars, secret_patterns=(), allowed_subject_prefixes=None)` |
| `mltgnt.memory.core_render` | `MANDATORY_KINDS`, `mandatory_bytes`, `render_core(entries, *, max_bytes=4096, heading="## Memory") -> str` |
| `mltgnt.memory.scoring` | `ScoredEntry` (`text`, `score`), `score_entries(query, entries, *, chroma_collection=None)` (loads numpy) |

### `mltgnt.skill`

| Module | Names |
|--------|-------|
| `mltgnt.skill` | `SkillMeta`, `check_fence(skills_dir, ledger, code_paths, *, ledger_ref=None, code_refs=None) -> list[tuple[str, Finding]]`, `check_import_fence(skills_dir, tools_ledger, ledger, packages, *, tools_ref=None, ledger_ref=None) -> list[str]`, `check_portable(skills_dir, ledger, packages, root_envs, *, ledger_ref=None) -> tuple[list[SkillStage], list[tuple[str, Finding]]]`, `discover(paths, entry_file="SKILL.md", *, diagnostics_dir=None) -> dict[str, SkillMeta]`, `load(meta) -> SkillFile`, `missing_requires(skills, *, provided) -> dict[str, list[str]]`, `run(skill, persona, arguments, chat_input, extra_context=None, *, persona_weight=None) -> SkillRunResult`, `load_script(path) -> ModuleType` (imports a script below a `scripts/` directory; sibling modules such as `_host` resolve against that directory only, and `sys.path` and the sibling `sys.modules` entries are restored afterwards) |
| `mltgnt.skill.chat_approval` | `CHAT_APPROVAL_LIFETIME`, `ChatApprovalPost` (`ask`, `message_id`, `pending`), `chat_approval_store(state_dir) -> AskStore`, `post_approval_ask(client, store, *, space, thread, body, lines, context, audience, now, expires_at=None, language=None, extra=None, persona_id=None) -> ChatApprovalPost`, `chat_approval_reaction_hook(state_dir, client, *, skills, jobs_dir, exec_done_dir, timeout=120.0, clock=None, runner=None, language=None, start_turn=None)`, `resume_approved_asks(state_dir, client, *, skills, jobs_dir, exec_done_dir, timeout=120.0, clock=None, runner=None, language=None, start_turn=None) -> tuple[str, ...]` |
| `mltgnt.skill.signals` | `SignalSplit` (`body`, `status`, `declarations`, `violations`; `declarations` hold `DeclaredLine` entries, see [`mltgnt.skill.declarations`](#mltgntskilldeclarations)), `StatusSplit` (`body`, `status`, `violation`), `format_status_line(word) -> str`, `split_signals(text, meta: SkillMeta) -> SignalSplit`, `split_status_lines(text, status_markers) -> StatusSplit` |
| `mltgnt.skill.catalog` | `CatalogEntry` (`name`, `description`, `issue`, `updated`, `path`), `IssueRef` (`repo`, `number`), `build_catalog(repo, skills_dir, rev="HEAD", *, issue_repo=None) -> list[CatalogEntry]`, `render_markdown(entries, titles=None) -> str` |

`Outcome` (`ok`, `skipped`, `failed`) is only importable from `mltgnt.skill.outcome`; Scheduled skill runs use `run_skill` in `mltgnt.scheduler.actions.skill`.

### `mltgnt.skill.declarations`

No `__all__`. Public names: `DeclaredLine`, `DeclarationResult`, `DeclarationError`, `split_declarations`, `check_declarations`, `run_declaration`, `parse_declaration_item`, `parse_declarations_frontmatter`, `parse_run_frontmatter`, `build_run_command`, `resolve_run_argv`, `is_path_like_arg`, `declaration_line_re`.

Keys of a `declarations` entry in SKILL.md frontmatter:

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Line name, `^[A-Z][A-Z0-9_]*$` |
| `payload` | `none` | `none`, `text` or `json` |
| `run` | none | Handler argv; a line with `run` is consumed by its handler |
| `needs` | `[]` | Context keys the handler needs (requires `run`) |
| `approval` | `false` | Ask for approval before running (requires `run`) |
| `memory` | `false` | Scheduled skill job: store this line's payload in persona memory in place of the posted text. Needs `payload: text`, no `run`, and at most one entry per skill; needs no receiver |
| `continue_turn` | `false` | Needs `approval: true`. After the approve reaction ran every line of the question, start one follow-up turn in the thread instead of posting the result text |

Keys of `turn_context` in SKILL.md frontmatter (text added to the prompt of each conversation turn by `PersonaTurnHandler`):

| Key | Default | Meaning |
|---|---|---|
| `run` | required unless `body: always` | Argv, same shape as top-level `run`. Its standard output (stripped) is added to the prompt |
| `body` | `never` | `never`, `with_output` (add the skill body only when the output is not empty) or `always`. The body comes before the output |

The command runs with the host root as working directory, no standard input, and a time limit of `TURN_CONTEXT_TIMEOUT_SEC` (10 seconds). Its environment is a copy of the process environment minus names matching `task_env_deny` of the ghdag project config, except names in `env_passthrough`. `MLTGNT_CONVERSATION_ID` (the turn's `conversation_id`) and `MLTGNT_PERSONA` (the persona name) are set after the deny filter, so `task_env_deny` cannot drop them. Unmet `requires`, `env_passthrough` or `bin`, a non-zero exit code, a timeout or a start failure log one warning and skip the skill (with `body: always` only the body is added); standard error is never added to the prompt. A turn never fails because of `turn_context`.

### `mltgnt.scheduler`

| Module | Names |
|--------|-------|
| `mltgnt.scheduler` | `PersonaScheduler`, `ScheduleJob` (`ScheduleJob.from_dict(raw, default_timezone=...)`), `atomic_write_text(path, text)`, `load_schedule_jobs(yaml_path, *, default_timezone) -> list[ScheduleJob]` |
| `mltgnt.patrol` | `ack_reply(state_dir, job_id, space, thread, now, *, text=None, author=None) -> set[str]`, `ack_reply_result(state_dir, job_id, space, thread, now, *, text=None, author=None) -> AckReplyResult` (`target_ids`, `approval_id`) |
| `mltgnt.patrol.asks` | `apply_patrol_ask_answer(state_dir, ask, now)`, `patrol_ask_store(state_dir) -> AskStore`, `patrol_reaction_hook(state_dir, client, *, clock=None)` |

```text
PersonaScheduler(slack, *, config=None, state_dir=None, yaml_path=None, salt="", timezone=None, jobs=None,
    persona_channels=None, default_channel=None, record_memory=False,
    repo_root=None, persona_dir=None,
    memory_config=None, turn_handler=None, state_keep_days=30,
    declaration_values=None, persona_post_display=False, default_post_kwargs=None,
    declaration_receivers=None, patrol_inbox_dir=None, event_receivers=())
```

`slack` is a `MediaClient` or `None`. State and schedule paths come from `state_dir` / `yaml_path` / `jobs` or `config`; `yaml_path` may be a file or a directory of `*.yaml` files. A missing path or a non-IANA `timezone` raises `ConfigError`. See [Scheduler jobs](#scheduler-jobs).

`event_receivers` are called with `RunEvent(kind="scheduled_post", phase="finished")` once after each successful post through the scheduler, including failure, skip and missed-window notices and patrol posts. Nothing is emitted for `notify: silent`, without a client, or when the client returns no message id. `conversation_id` is `<space>:<thread>`; the thread is the new message itself when the post starts one, and `""` when no id can be built. `job_id` is the schedule job id. A raising receiver is logged and does not affect the post.

### `mltgnt.media`

| Module | Names |
|--------|-------|
| `mltgnt.media` | `MediaEvent`, `MediaConfig` (see [Media settings](#media-settings)), `MediaBridge`, `MediaBridgeComponent(start, *, mode, backoff_sec, on_exit=None)`, `HookRegistry`, `id_map` (`mltgnt.interfaces.id_map`), `is_cancel_request(text, language=None)`, `record_thread_replies(inbox_dir)`, `MediaReaction` (`space_id`, `message_id`, `name`, `author`, `from_bot=False`, `raw=None`) |
| `mltgnt.media.slack.inbound` | `strip_mentions(text) -> str`, `thread_ts_from_event(event) -> str`, `to_media_event(event, *, strip_bot_mentions=None, text_override=None) -> MediaEvent`, `to_media_reaction(event, *, bot_user_id=None) -> MediaReaction \| None` |
| `mltgnt.media.slack.history` | `extract_text_from_message(message) -> str` |
| `mltgnt.media.slack.mrkdwn` | `markdown_to_mrkdwn(text, *, wikilink=None) -> str` |
| `mltgnt.media.slack.media_store` | `SaveImagesResult` (`saved`, `skipped`), `SavedMedia` (`path`, `file_id`, `mimetype`, `original_name`, `downscaled`), `SkippedMedia` (`file_id`, `original_name`, `mimetype`, `size`, `reason`), `safe_filename(file_id, name, ext, dest_dir) -> str`, `save_images(event, *, dest_root, tz, token=None, fetch=None, logger=None, max_bytes=20971520) -> SaveImagesResult` |

```text
MediaEvent(space_id, conversation_id, message_id, author, text, attachments=(), raw=None, from_bot=False)
MediaBridge(client, handler, config, hooks=None, *, pending_prefix="pending-")
MediaBridge.handle_event(event, *, auto_reply=True) -> TurnResult | None
MediaBridge.handle_reaction(reaction: MediaReaction) -> None   # runs the HookRegistry.on_reaction hooks
MediaBridge.deliver_result(uid, body, *, post_options=None) -> str | None
MediaBridge.start_turn(space, thread, text, *, persona_id=None, key) -> Literal["ran", "queued", "failed"]
MediaBridge.release(space, conversation_id) -> None            # drain a conversation left running after a restart
HookRegistry.on_reaction(fn: OnReaction) -> OnReaction         # also on_inbound, before_dispatch, after_post, on_result
```

Adapters, imported from their submodules: `mltgnt.media.slack.client.SlackClient` and `mltgnt.media.slack.app.build_app` (`slack` extra), `mltgnt.media.webchat.client.WebChatClient` and `mltgnt.media.webchat.app.create_app` (`webchat` extra), `mltgnt.media.hub.client.HubClient` and `mltgnt.media.hub.subscriber.HubSubscriber` (`hub` extra).

### Internal names

| Module | Internal names |
|--------|----------------|
| `mltgnt.skill.signals` | `RESERVED_STATUS_WORDS`, `outcome_for_status`, `status_line_instruction`, `status_markers_of`, `status_repair_prompt`, `status_violation` |
| `mltgnt.conversation.migrate` | `CODE_KEY_COLLISION`, `CODE_KEY_UNREADABLE`, `require_conversation_stores` |
| `mltgnt.bridges.permission` | `uses_command_tools` |
| `mltgnt.bridges.ghdag_bridge` | `Permission` (re-export of `ghdag.llm.Permission`), `RESUME_UNAVAILABLE`, `ResumeRun`, `fanout_children_count` |

## Error Reference

Every `MltgntError` has a stable `code` and an optional `hint`; the CLI prints `error[CODE]: <message>` and, when a hint is set, `hint: ...` on stderr. Exit codes are in the [exit code table](#exit-codes).

| Exception | Module | Bases | Default `code` |
|-----------|--------|-------|----------------|
| `MltgntError` | `mltgnt.exceptions` | `Exception` | `MLTGNT_ERROR` |
| `ConfigError` | `mltgnt.exceptions` | `MltgntError` | `CONFIG_INVALID` |
| `EngineConfigError` | `mltgnt.exceptions` | `ConfigError`, `ValueError` | `DEFAULT_ENGINE_INVALID`, `ENV_REMOVED` |
| `ScheduleConfigError` | `mltgnt.exceptions` | `ConfigError`, `ValueError` | `SCHEDULE_INVALID` |
| `MediaConfigError` | `mltgnt.exceptions` | `ConfigError`, `ValueError` | `MEDIA_CONFIG_INVALID`, `MEDIA_EXTRA_UNKNOWN_KEY` |
| `PatrolConfigError` | `mltgnt.exceptions` | `ConfigError`, `ValueError` | `PATROL_CONFIG_INVALID` |
| `NotConfiguredError` | `mltgnt.exceptions` | `ConfigError`, `RuntimeError` | `CONVERSATION_NOT_CONFIGURED` |
| `DependencyError` | `mltgnt.exceptions` | `MltgntError` | `DEPENDENCY_FAILED` |
| `PersonaValidationError` | `mltgnt.persona` | `MltgntError` | `PERSONA_INVALID` |
| `SkillLoadError` | `mltgnt.skill.models` | `MltgntError` | `SKILL_LOAD_FAILED`, `SKILL_UNKNOWN_KEY`, `SKILL_SCRIPT_NOT_FOUND`, `SKILL_SCRIPT_OUTSIDE_SCRIPTS` |
| `DeclarationError` | `mltgnt.skill.declarations` | `MltgntError`, `ValueError` | `SKILL_DECLARATION_INVALID` |
| `ReflectionParseError` | `mltgnt.memory.reflection` | `MltgntError`, `ValueError` | `REFLECTION_PARSE_FAILED` |
| `MemoryFormatError` | `mltgnt.memory._format` | `MltgntError`, `ValueError` | `MEMORY_FORMAT_OUTDATED` |
| `DreamInvalidError` | `mltgnt.memory.dream.api` | `MltgntError`, `ValueError` | `DREAM_INVALID` |
| `AskStoreError` | `mltgnt.ask.store` | `MltgntError`, `ValueError` | `ASK_STORE_INVALID` |
| `AskInputError` | `mltgnt.ask.store` | `MltgntError`, `ValueError` | `ASK_INPUT_INVALID` |
| `PatrolStateError` | `mltgnt.patrol.state` | `MltgntError`, `ValueError` | `PATROL_STATE_INVALID` |
| `HubMessageError` | `mltgnt.exceptions` | `MltgntError`, `ValueError` | `HUB_MESSAGE_INVALID` |
| `PersonaNotFoundError` | `mltgnt.exceptions` | `MltgntError`, `FileNotFoundError` | `PERSONA_NOT_FOUND` |

An instance may carry another code than its class default.

| Code | When it occurs |
|------|----------------|
| `MLTGNT_ERROR`, `USAGE_INVALID` | A plain `MltgntError` with no specific code; an unknown option or missing argument on the command line |
| `CONFIG_INVALID`, `DEFAULT_ENGINE_INVALID`, `MEDIA_CONFIG_INVALID`, `PATROL_CONFIG_INVALID`, `NOTES_COMMIT_CONFIG_INVALID`, `HUB_UNKNOWN_KEY`, `MEDIA_EXTRA_UNKNOWN_KEY` | A config file, argument or value is invalid, an engine setting is not a valid engine, a hub server room mapping has unknown keys, or `SlackClient` gets unknown `extra` keys; the hint names the field or lists the allowed keys (for `extra`, the allowed `extra` keys). Also raised at construction for a negative number in `ConversationConfig` / `MemoryConfig`, an unknown word in `RunEvent` / `SpacePersonaEntry`, and a negative `progress_min_interval_sec` or `max_upload_bytes` in a media config (`MEDIA_CONFIG_INVALID`) |
| `SCHEDULE_INVALID`, `SCHEDULE_UNKNOWN_KEY`, `SCHEDULE_JOB_NOT_FOUND`, `SCHEDULE_JOB_RUNNING`, `SCHEDULE_STATE_UNWRITABLE` | The schedule YAML is invalid (including a value of the wrong type or `null`), has unknown keys or repeats a job id; `run-once` names an unknown job (the hint lists the valid ids) or one whose running marker is held by a live process; a `depends_on` entry names an unknown or disabled job; `run-once` cannot create the running marker because the state directory is not writable (`SCHEDULE_STATE_UNWRITABLE`) |
| `HOST_ROOTS_INVALID`, `HOST_ROOTS_ALREADY_SET`, `ENV_REMOVED`, `CONVERSATION_NOT_CONFIGURED`, `DEPENDENCY_FAILED` | `HostRoots` paths are not separate directories; `set_host_roots` gets a different value twice; a removed environment variable (`REPO_ROOT`, `THREAD_PERSONA_TTL_DAYS`, `MLTGNT_DEFAULT_ENGINE`) is set; storage is used before `mltgnt.conversation.configure()`; a lock, git command or extra is unavailable |
| `PERSONA_INVALID`, `PERSONA_UNKNOWN_KEY`, `SKILL_LOAD_FAILED`, `SKILL_UNKNOWN_KEY`, `SKILL_DECLARATION_INVALID` | Persona frontmatter has a value of the wrong type, or the persona file is not UTF-8, has no frontmatter, has frontmatter that is not a mapping, or has broken YAML; persona frontmatter has unknown keys; the ghdag tools listing fails; `load` finds an unknown top-level SKILL.md key (the hint names the closest allowed key); a skill declaration check fails, or a declaration entry is invalid at load time |
| `SKILL_SCRIPT_NOT_FOUND`, `SKILL_SCRIPT_OUTSIDE_SCRIPTS` | `load_script` gets a path that is not an existing file or cannot be loaded; the file has no parent directory named `scripts` (expected layout `<skill>/scripts/<name>.py`) |
| `SKILL_CAPABILITY_TOOLS_INVALID`, `SKILL_NAMED_COMMANDS_INVALID`, `SKILL_REQUIRES_UNCHECKED`, `COMMAND_NAME_CONFLICT`, `PERMISSION_CAPABILITY_UNMAPPED`, `PERMISSION_ENGINE_UNSUPPORTED` | `SkillConfig` fields are malformed; skills declare `requires` but `provided_capabilities` is unset; a skill command and a named command share a name; `capability_tools` misses a required capability; the engine cannot take assembled permissions |
| `DREAM_NOT_FOUND`, `DREAM_CATEGORY_NOT_FOUND`, `DREAM_INVALID`, `MEMORY_STORE_NOT_FOUND`, `MEMORY_FORMAT_OUTDATED`, `MEMORY_RECORD_INVALID`, `REFLECTION_PARSE_FAILED` | No dream summary or category; a `dream.json` exists but cannot be read or parsed; `--chat-dir` is missing; the memory store or a record is not format version 2 (run `mltgnt memory migrate`); a reflection reply is not valid JSON |
| `CONVERSATION_FORMAT_OUTDATED`, `CONVERSATION_KEY_UNREADABLE`, `CONVERSATION_KEY_COLLISION`, `CONVERSATION_STORE_READ_FAILED`, `CONVERSATION_STORE_WRITE_FAILED` | A conversation store is not format version 2 (run `mltgnt conversation migrate`); the migration meets an unreadable entry, a key collision, or a store directory it cannot read or write |
| `ASK_INPUT_INVALID` | An argument passed to `post_ask` or `AskStore` is invalid (naive datetime, bad options, duplicate `message_id`); the hint says what to pass |
| `ASK_STORE_INVALID`, `PATROL_STATE_INVALID` | The ask store or the patrol state under `state_dir` is invalid or corrupt |
| `HUB_MESSAGE_INVALID` | A hub identifier, address, display, message or revision body is invalid; the `hint` says what the field accepts. Constructing `HubMessage` or `HubRevision` with an unknown `kind` or `status` is rejected; received rows and post bodies keep an unknown `status` string |
| `PERSONA_NOT_FOUND` | `load_persona`, `resolve_with_alias` or `load` finds no persona by that name, alias or file, or the persona directory is missing; the `hint` lists the available names or says to pass an existing `persona_dir`. It is also a `FileNotFoundError`, so existing `except FileNotFoundError` handlers keep working |

Built-in exceptions raised by the public API:

| Exception | Raised by |
|-----------|-----------|
| `TypeError` | `PersonaScheduler` (when `slack` has no `post`), `set_language_pack` |
| `RuntimeError` | `build_app` / `start_socket_mode` when the token variable is unset. `thread_index` and `session_compact` helpers used before configuration raise `NotConfiguredError`, a `RuntimeError` subclass |
| `ImportError` | The Slack / WebChat app functions when the extra is not installed |

## Protocols / Extension Points

| Extension point | Module | Contract | Consumed by |
|-----------------|--------|----------|-------------|
| `MediaClient` | `mltgnt.interfaces.media` | `post` / `update` / `set_status` / `upload` / `react` | `PersonaScheduler`, `MediaBridge`. Implemented by `SlackClient`, `WebChatClient`, `HubClient` |
| `TurnHandler` | `mltgnt.interfaces.turn` | `handle(turn: TurnInput) -> TurnResult`. `TurnInput` may carry `author_id` (optional). `TurnResult.kind` is `"reply"` or `"task"`; it also carries `text`, `task_ref`, `reaction`, `post_options`, `posted_message_id` (only for `kind="reply"`: id of a message the handler already posted; the bridge then does not post `text` again), and `error` (code of the failure when the turn failed, for example `TIMEOUT`; `None` for a normal reply; the text is still what the user sees) | `MediaBridge` |
| `HookRegistry` hooks | `mltgnt.media` | `OnInbound(event) -> None`, `BeforeDispatch(turn) -> None`, `AfterPost(result, message_id) -> None`, `OnResult(uid, body) -> None`, `OnReaction(reaction) -> None`; all hooks only notify, and an exception is logged and ignored. To skip or change a turn, decide before `handle_event`, use `auto_reply=False`, or change the input in `TurnHandler.handle` | `MediaBridge` |
| `EventHandler` | `mltgnt.media.webchat.app` | `handle_event(event: MediaEvent)` | `create_app`. `MediaBridge` satisfies it |
| `DaemonComponent` | `mltgnt.daemon` | `name` property, non-blocking `start()`, `stop()` | `mltgnt run` |
| `HubTransport` | `mltgnt.interfaces.hub` | `send`, `poll`, `revise`, `guard_context` for hub HTTP relay | `HubClient`, `UrllibTransport`, `HubSubscriber` |
| `EventHandler` | `mltgnt.media.hub.subscriber` | `handle_event(event: MediaEvent, **kwargs)`; called with `auto_reply=False` for rooms configured with `auto_reply: false` | `HubSubscriber` polls rooms and delivers inbound events |
| `EventReceiver` | `mltgnt.interfaces.events` | `Callable[[RunEvent], None]` | `PersonaTurnHandler(event_receivers=...)`, `PersonaScheduler(event_receivers=...)` |
| `AskReceiver` | `mltgnt.ask` | `Callable[[Ask], None]` | `post_ask`, `answer_from_reaction`, `expire_asks` (`receivers=`) |
| `PersonaProtocol` | `mltgnt.interfaces` | Structural persona type. `Persona` satisfies it | Skill runner, routing |
| `LanguagePack` | `mltgnt.config.language` | Frozen dataclass of locale vocabulary | See [LanguagePack](#languagepack) |

A custom chat medium only needs to satisfy the `MediaClient` Protocol:

```python
from mltgnt.interfaces.media import MediaClient, Status


class ConsoleMedia:
    def post(self, text, space, thread=None, *, extra=None):
        print(f"[{space}] {text}")
        return "m-1"

    def update(self, message_id, text):
        return True

    def set_status(self, message_id, status):
        return True

    def upload(self, path, space, thread=None):
        return False

    def react(self, message_id, name):
        return False


media = ConsoleMedia()
assert isinstance(media, MediaClient)  # runtime-checkable
media.set_status(media.post("hello", "general"), Status.DONE)
```

## Troubleshooting

- `ModuleNotFoundError: No module named 'slack_bolt'` (an `ImportError`): install the extra (`mltgnt[slack]`, `mltgnt[webchat]`, `mltgnt[hub]`). `mltgnt hub serve` prints `error[DEPENDENCY_FAILED]: fastapi is not installed; install the extra: pip install 'mltgnt[hub]'` and exits `3`.
- `error[CONVERSATION_NOT_CONFIGURED]: thread_index is not configured; call mltgnt.conversation.configure() first`: call `mltgnt.conversation.configure(ConversationConfig(...))` before using the queue, session or thread stores.
- `ENV_REMOVED`: `REPO_ROOT is no longer read`: unset it and call `mltgnt.config.set_host_roots(HostRoots(notes=..., host=...))`. `THREAD_PERSONA_TTL_DAYS is no longer read`: unset it and set `ConversationConfig.thread_persona_ttl_days`. `MLTGNT_DEFAULT_ENGINE is no longer read`: unset it and set `ops.engine` in each persona definition that needs another engine.
- `mltgnt run` prints `error[DEPENDENCY_FAILED]: Another instance is already running (pid 12345, PID file /tmp/mltgnt_daemon.pid).` followed by `hint: stop the process that holds the PID lock, or pass a different --pid-file`, and exits `3`: another process holds the PID lock. Stop it, or pass a different `--pid-file`. The `pid` part is left out when the PID file has no valid PID.
- Memory files are written but never committed: add `.ghdag/vcs.yml` with `sinks.memory` (see [Configuration](#configuration)).
- `error[CONVERSATION_FORMAT_OUTDATED]: conversation stores are not format version 2: ...`: run the command in the `hint:` line (`mltgnt conversation migrate --queue-dir ... --sessions-dir ... --thread-index-dir ...`); `--dry-run` previews it.

## Public API Stability

Versions are `0.Y.Z` git tags. A minor release (`0.Y.0`) may change the API; a patch release does not. `CHANGELOG.md` records changes and marks breaking ones `BREAKING`.

- Public modules, each with `__all__` (the package root `mltgnt.__all__` is empty): `mltgnt`, `mltgnt.agent`, `mltgnt.ask`, `mltgnt.bridges`, `mltgnt.bridges.ghdag_bridge`, `mltgnt.bridges.permission`, `mltgnt.config`, `mltgnt.config.language`, `mltgnt.conversation`, `mltgnt.conversation.migrate`, `mltgnt.conversation.session_compact`, `mltgnt.conversation.session_store`, `mltgnt.conversation.thread_index`, `mltgnt.conversation.thread_persona_store`, `mltgnt.conversation.thread_queue`, `mltgnt.daemon`, `mltgnt.interfaces`, `mltgnt.interfaces.events`, `mltgnt.interfaces.hub`, `mltgnt.interfaces.id_map`, `mltgnt.interfaces.media`, `mltgnt.media`, `mltgnt.media.slack.history`, `mltgnt.media.slack.inbound`, `mltgnt.media.slack.media_store`, `mltgnt.media.slack.mrkdwn`, `mltgnt.memory`, `mltgnt.memory.core_render`, `mltgnt.memory.scoring`, `mltgnt.memory.semantic`, `mltgnt.memory.tools`, `mltgnt.patrol`, `mltgnt.patrol.asks`, `mltgnt.persona`, `mltgnt.persona.frontmatter`, `mltgnt.routing`, `mltgnt.routing.channel_router`, `mltgnt.scheduler`, `mltgnt.skill`, `mltgnt.skill.catalog`, `mltgnt.skill.chat_approval`, `mltgnt.skill.signals`.
- The supported surface is the names in the `| Module | Names |` tables of these modules in [Public API](#public-api), the CLI and the configuration schema. Names in the `| Module | Internal names |` table and all other modules may change in any minor release.
- A renamed or removed API usually keeps a deprecated alias for one minor release; none is exported now.
- Pin an exact tag from [GitHub releases](https://github.com/sumipan/mltgnt/releases) in production.

## Security

To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

MIT, as set in `pyproject.toml`. See [`LICENSE`](LICENSE).
