# Changelog

## Unreleased

### Breaking changes

- `PersonaScheduler` no longer accepts `append_memory_fn=`; passing it raises `ConfigError` (`CONFIG_INVALID`). Migration: pass `record_memory=True` with `memory_config=MemoryConfig(...)`; mltgnt then writes the user and assistant entries through `append_memory_entry`.
- `MLTGNT_DEFAULT_ENGINE` is no longer read. `system_default_engine()` always returns `SYSTEM_DEFAULT_ENGINE` and raises `EngineConfigError` (code `ENV_REMOVED`) when the variable is set to a non-blank value. Migration: unset `MLTGNT_DEFAULT_ENGINE` and set `ops.engine` in each persona definition that should use another engine.
- `mltgnt.skill.loader.load` now raises `SkillLoadError` (code `SKILL_UNKNOWN_KEY`) for unknown top-level SKILL.md frontmatter keys; the hint names the closest allowed key. `discover` logs and writes the hint to the diagnostics JSON. Migration: fix the key, or move host-specific data under top-level `extensions`.

### Other changes

- The memory lock (`persona_memory_lock`) uses `flock` through `ghdag.io.file_lock`; a crashed holder no longer blocks writes because the operating system releases the lock. The `.lock-memory-<persona>` file stays in `chat_dir` after release. If `chat_dir` is inside a git notes tree, add `.lock-memory-*` to its `.gitignore`, or the notes commit picks the file up once. A negative `timeout_sec` now makes one attempt instead of yielding `False` at once.
- `MemoryConfig.lock_stale_threshold_sec` defaults to `None`, is ignored, and logs one warning per process when set. Migration: remove it.
- Upgrade note: processes running the old and the new version do not exclude each other on the same memory directory (one uses `O_EXCL`, the other `flock`), so restart all of them together.
- The ghdag lower bound is now `0.169.0`.
- Invalid hub identifiers, addresses, display fields, message rows and bodies, and revision bodies now raise `HubMessageError` (`HUB_MESSAGE_INVALID`, a subclass of `MltgntError` and `ValueError`) with a `hint`, instead of a plain `ValueError`. Messages are unchanged and existing `except ValueError` handlers still catch it.
- README import guidance names only public modules and `__all__` names (`LLMCaller` and `ToolExecutor` come from `mltgnt.agent`), and a convention test checks the "Public API" and extension point tables against `__all__`.
- The `__all__` lists of `mltgnt.config`, `config.language`, `daemon`, `interfaces.hub`, `interfaces.id_map`, `interfaces.media`, `media._core.*`, `media.hub.*`, `media.webchat.*` and `scheduler.actions.dream` now include the names other mltgnt modules import. `mltgnt.interfaces.hub._validate_identifier` is renamed to `validate_identifier` with no alias. A new convention test keeps every `from X import name` inside `X.__all__`. Other import paths are unchanged.
- `mltgnt.memory.__all__` now lists `format_timestamp` (read by `scheduler/actions/reflect.py`, `agent/persona_turn.py` and others), `to_storage_datetime` (read by `scheduler/actions/reflect.py`) and `DEFAULT_COMMIT_DEBOUNCE_SEC` (read by `scheduler/actions/reflect.py`); `entry_to_json` stays out and `scheduler/actions/reflect.py` uses `serialize_entry`. The `__all__` of `memory.semantic`, `memory.reflect_job`, `memory.reflection`, `memory.core_render`, `memory.context`, `memory.tools`, `memory.episodes`, `memory.archive`, `conversation.session_store` and `conversation.thread_queue` now list the names other modules import. In `conversation.session_store`, `_KIND_TURN`, `_KIND_COMPACTED` and `_read_entries` are renamed to `KIND_TURN`, `KIND_COMPACTED` and `read_entries` with no alias. Other import paths are unchanged.
- `mltgnt.memory.dream` now exports `DreamSummary`, `read_dream` and `write_dream` in `__all__`, `mltgnt.memory.dream.selector` exports `DreamSelector`, and `mltgnt.memory.dream.synthesizer` exports `Synthesizer`. Import paths are unchanged.
- `Synthesizer.synthesize` and `run_dream_action` require `timezone=`; dream summary `updated_at` uses the scheduler time zone instead of a fixed one. Migration: callers of `Synthesizer.synthesize` pass `timezone="<IANA name>"`. The `--timezone` help and the invalid-time-zone hints now describe `UTC` or the `Area/City` form.

- `mltgnt.persona` exports `check_persona_fence` and `mltgnt.skill` exports `check_fence`, `check_import_fence` and `check_portable`; the CLI imports them from there. The skill frontmatter schema now has `examples`, and `examples` is accepted as a schema annotation.
- Schedule files with a non-bool `enabled`, a non-list `depends_on`, an `on_chain_failure` other than `abort_notify` or `silent`, or `id: null` now raise `ScheduleConfigError` (`SCHEDULE_INVALID`) instead of being read as something else, and every schedule error carries a `hint`. Existing schedules that used other values must be corrected; there is no migration code.
- `README.md` and `llms.txt` were rewritten to match the source: the Error Reference lists every exception class and error code, `README.md` has a Troubleshooting section, and `llms.txt` lists all 15 CLI commands.
- Schedule files with a non-integer `timeout_seconds` or `interval_minutes`, and schedule files that are not UTF-8 text, now raise `ScheduleConfigError` (`SCHEDULE_INVALID`) with a `hint` naming the job and key or the file path, instead of a bare `ValueError` or `UnicodeDecodeError`.
- `mltgnt skill catalog` build failures now report `error[DEPENDENCY_FAILED]` with a hint and exit code `3` instead of `error[MLTGNT_ERROR]` and exit code `1`; `build_catalog` raises `DependencyError`, still a subclass of `MltgntError`.
- `thread_index` (`_thread_index_dir`, `_posts_dir`) and `session_compact` (`audit_path`, the LLM factory check in `compact`) now raise `NotConfiguredError` (code `CONVERSATION_NOT_CONFIGURED`) with a hint instead of a plain `RuntimeError`; it still subclasses `RuntimeError`.
- Unknown keys in a hub server room mapping now raise `ConfigError` with code `HUB_UNKNOWN_KEY` and an `Allowed: ...` hint (was `CONFIG_INVALID` with message `unexpected room fields`); media modules read the environment through `mltgnt.env`.
- `PersonaTurnHandler` has a `memory_dir(persona_stem) -> Path | None` hook, `resolve_persona` may return a `pathlib.Path`, `RewriteRequest` has an optional `then`, and `fallback` may be a callable.
- `append_memory_entry` and `append_turn_episodes` accept an optional `at` (timezone-aware `datetime`) for the stored timestamp.
- Script-only skills run by the scheduler get upstream output through the `MLTGNT_UPSTREAM_FILE` environment variable.
- `thread_queue`, `session_store`, `thread_index`, `thread_persona_store` and `session_compact` no longer export `configure` in `__all__`; use `mltgnt.conversation.configure`.
- With the ghdag version mltgnt requires, setting `GHDAG_VCS_CONFIG` stops any ghdag command with `ENV_MOVED`, and `ENABLE_GIT` is not read.
- `mltgnt.__all__` has been empty since 0.150.0, and 0.125.0 added the keyword-only `pack` parameter to `extract_triage_section` and moved the legacy heading aliases into `LanguagePack.persona_section_aliases` (these notes moved here from `README.md`).
- `session_compact.compact` no longer rewrites the conversation log when the LLM returns an empty or whitespace-only summary; it logs a warning, appends a `session_compaction_skipped` audit record with `reason: "empty_summary"`, and returns the no-op result (nothing is written with `dry_run=True`).
- Removed the modules `mltgnt.agent.deterministic_gate`, `mltgnt.agent.dispatch_decision` and `mltgnt.agent.dispatch_preflight`; they were not exported and nothing in mltgnt used them. The `LanguagePack` fields `work_request_markers`, `create_request_markers` and `deferred_patterns` stay.
- Unrecognized arguments on a subcommand (for example `mltgnt hub serve --config x.yml`) now end with `hint: run 'mltgnt <command> --help'` for the command that was called instead of `hint: run 'mltgnt --help'`; messages, the `USAGE_INVALID` code and exit code `2` are unchanged.
- `ConfigError` raised for argument errors in `PersonaScheduler`, `PersonaTurnHandler` and `mltgnt schedule run-once` now carries a `hint` naming the argument to pass or drop; messages and codes are unchanged.
- `ConfigError` raised by `mltgnt skill lint/explain/fence/import-fence/portable` and `mltgnt persona fence` (missing directories, ledgers and code paths, unreadable ledgers) now carries a `hint`; messages and codes are unchanged. `mltgnt skill explain` now reports a non-UTF-8 `--result` file as `error[CONFIG_INVALID]` with the path and exit code `2` instead of a traceback.
- `mltgnt hub serve` config errors from `load_server_config` now carry a `hint:` that names the key and its correct shape (messages and the `CONFIG_INVALID` code are unchanged), and a config file that is not valid UTF-8 now ends in `error[CONFIG_INVALID]: config is not UTF-8 text: <path>` with exit code `2` instead of a traceback. Hints never contain token values.
- mltgnt now requires `ghdag>=0.168.0` and uses ghdag's public cancel (`request_cancel`), engine-paused (`EnginePausedError`) and done-code (`DONE_RESUME_*`, `DONE_FANOUT_CHILD_FAILED`) names instead of private copies.
- `mltgnt conversation migrate` now reports a store directory it cannot read (for example a path under a regular file, or a permission error) as `error[CONVERSATION_STORE_READ_FAILED]` with a hint and exit code `2`, instead of a traceback. `read_store_version` and `write_store_marker` raise `ConfigError` for `OSError`; `mltgnt.conversation.configure` (`require_conversation_stores`) now raises `ConfigError` instead of a bare `OSError` for these read and write failures; a missing store directory is still treated as empty.
- `mltgnt schedule run-once` errors for a bad `--scheduler` factory now name `--scheduler` instead of `--components`; the import, attribute and callable errors of both commands now start with the flag name.
### Breaking changes

- `dedupe_trailing_repeated_block`, `extract_final_assistant_text`, `sanitize_result_body` and `strip_leading_paragraphs` are no longer exported from `mltgnt.media` (import them from `mltgnt.media._core.sanitizer` if needed), and `run_skill_contract` is no longer exported from `mltgnt.agent` (it stays in `mltgnt.agent.work_loop`). `PersonaTurnHandler(should_record=...)` is removed and raises `ConfigError` (`CONFIG_INVALID`). Migration: pass `TurnInput(record=False)` for turns that must not be recorded.
- Removed the modules `mltgnt.memory.search`, `mltgnt.memory._iterative` and `mltgnt.memory._sufficiency`, with `read_memory_by_relevance` (also removed from `mltgnt.memory`), `read_memory_with_sufficiency_check`, `read_memory_iterative`, `IterativeRetriever`, `judge_sufficiency`, `SufficiencyResult` and `SearchAction`, and removed `mltgnt.skill.discover_bodies`. Nothing in mltgnt used them. Migration: read memory with `build_memory_context` or `read_memory_tail_text`. To rank entries, pass the texts from `read_memory_entries` to `score_entries` (`mltgnt.memory.scoring`). Instead of `discover_bodies`, call `mltgnt.skill.discover` and read the file at each `SkillMeta.path`.
- Removed the module `mltgnt.routing.agentic_discover` with `AgenticSkillDiscoverer` and `DiscoverResult`, and `judge_for_discover` / `DiscoverVerdict` (`mltgnt.memory`, `mltgnt.memory._sufficiency`). Nothing in mltgnt used them; there is no replacement.
- Removed the Matrix medium. `mltgnt.media.matrix` no longer exists, including `MatrixClient`, `MatrixMediaConfig`, `MatrixSubscriber`, `MatrixTransport` and `UrllibMatrixTransport`. Migration: build a Matrix medium outside the package on the `MediaClient` protocol (`mltgnt.interfaces.media`).

### Changed

- `ConfigError` raised by `SkillConfig`, `NotesCommitConfig`, `HostRoots` and `set_host_roots` now carries a `hint` with a correct example; codes and messages are unchanged.

### Internal

- Added CLI tests for `mltgnt skill portable` and `mltgnt skill import-fence` covering stages, ledgers, import forms, malformed lines and configuration errors. Behavior does not change.
- Removed the unused module `mltgnt.skill.matcher` and its helper types in `mltgnt.skill.models` (`SkillMatchResult`, `MatchKind`, `make_rationale`, `rationale_kind`). Behavior does not change.
- Removed unused code that nothing in mltgnt called: `validate_tool_refs` and `_get_available_tools` (`mltgnt.skill.loader`), `slack_post_kwargs_from_meta` (`mltgnt.persona.frontmatter`), `is_name_shape` and `_NAME_SHAPE_RE` (`mltgnt.skill.signals`), `Synthesizer.synthesize_global`, `read_interval_last_fired` (scheduler state), `Persona.build_review_prompt`, `PersonaScheduler._find_job` and `MemoryEntry.same_thread`. Behavior does not change.
- Environment reads outside `media` go through `mltgnt.env`. A convention test rejects new `os.environ` / `os.getenv` reads elsewhere. Behavior does not change.
- `HubMediaConfig` and `WebChatMediaConfig` now raise `MediaConfigError` (a `ConfigError` and `ValueError`, code `MEDIA_CONFIG_INVALID`, hint `field: <name>`) for invalid field values, instead of a bare `ValueError`. The messages are unchanged and existing `except ValueError` handlers keep working.
- Patrol `quiet` settings and observations now raise `PatrolConfigError` (a `ConfigError` and `ValueError`, code `PATROL_CONFIG_INVALID`, hint `field: <name>`) instead of a bare `ValueError`. The messages are unchanged and existing `except ValueError` handlers keep working.

## v0.157.0 - 2026-12-25

### Breaking changes

- `run_job_with_reply` now strips trailing `PIPELINE_STATUS` lines from a successful body and maps the status word like `run_job` and `wait_job`: `SKIPPED` gives `Outcome.skipped("SKIPPED")`, `INVALID_STATE` gives `Outcome.failed("INVALID_STATE", body)`, and other words go to `Outcome.status`. `PIPELINE_STATUS` lines are no longer in `Outcome.body`. Migration: callers of `run_job_with_reply` read `Outcome.status` (or the `SKIPPED` / `INVALID_STATE` code) and must not expect status lines in `Outcome.body`; test doubles that replace `run_job_with_reply` must return the status on `Outcome.status` with a body that has no status lines. Known differences for output outside the documented reply layout (body, declaration lines, trailing status line): a reply with a reason after the status word and blank lines directly before the declaration lines keeps one more blank line before the reason text; when a status line has reason text or a trailing newline, the `CONTRACT_VIOLATION` detail of a scheduled skill shows the rebuilt line `PIPELINE_STATUS: <word>` and not the raw line; a declaration line placed after a status line no longer counts as part of the status run.
- The package no longer defaults to `Asia/Tokyo`; the time zone must be given, and a missing or invalid one fails when the configuration, job or scheduler is built. `MemoryConfig.timezone` is removed because nothing read it. Migration: pass `timezone="<IANA name>"` to `SchedulerConfig(...)` (`SchedulerConfig.timezone` is now required, and omitting it raises `TypeError`); build `PersonaScheduler` with `config=SchedulerConfig(...)` or with `timezone=...` (otherwise `ConfigError`); pass `default_timezone=...` to `load_schedule_jobs` and `ScheduleJob.from_dict`; pass `timezone=...` when you build `ScheduleJob` directly; remove `timezone=` from `MemoryConfig(...)`. An unknown job `timezone` raises `ScheduleConfigError` (`SCHEDULE_INVALID`).
- `$REPO_ROOT` in skill bodies now comes from `HostRoots.host`; the `REPO_ROOT` environment variable is no longer read. Migration: call `mltgnt.config.set_host_roots(HostRoots(notes=..., host=...))` before running skills; the `REPO_ROOT` environment variable is not needed by the package any more. With host roots unset and `REPO_ROOT` set, a skill that uses `$REPO_ROOT` raises `ConfigError` (`ENV_REMOVED`).
- `session_store.append_turn` no longer accepts `persona` or `raw_result_path`; passing either raises `TypeError`. Migration: pass `persona_id` instead of `persona`; drop `raw_result_path` (it was never stored).
- `SlackClient(web_client, config)` no longer accepts `default_channel`; passing it raises `TypeError`. Migration: drop `default_channel` from the constructor and pass the channel to each `post(text, space, ...)`. The value was never read.
- `SufficiencyResult.rewritten_query` was removed. Migration: read `result.action.query`, guarding for `result.action is None`.
- `mltgnt.conversation.session_store.configure_resume_check` was removed. Migration: delete the call. Resume eligibility is decided by the package (`resume_supported_fn` of the dispatch decision), and the stored callable never had an effect. No code path read it, so resume behaviour does not change.
- `mltgnt.scheduler` no longer exports `Outcome`; `from mltgnt.scheduler import Outcome` raises `ImportError`. Migration: `from mltgnt.skill.outcome import Outcome`. `mltgnt.ask.service` and `mltgnt.ask.store` no longer define `__all__`; import ask names from `mltgnt.ask`.
- `PersonaScheduler` no longer calls `post_message` on its client; every scheduler post goes through `MediaClient.post`. Display options are now passed as `extra` (keys other than `thread_ts`); `thread_ts` becomes the `thread` argument; `notify_silent` adds `silent`. Migration: implement `MediaClient.post(text, space, thread=None, *, extra=None)` and read display keys from `extra`. A client that only reacts to `post_message` no longer receives scheduler posts with display options. With a client that rejects unknown `extra` keys (for example `HubClient`), do not configure display options.
- `notify: slack_secretary`, `notify: slack_custom` and the job key `slack_channel` were removed from schedule YAML. They now raise `ScheduleConfigError` (`SCHEDULE_INVALID`) with a hint naming the replacement. `ScheduleJob.slack_channel` is gone. Migration:

  | Old | New |
  |---|---|
  | `notify: slack_secretary` | `notify: post` |
  | `notify: slack_custom` + `slack_channel: X` | `notify: post` + `space: X` |
- `SchedulePaths`, `discover_bodies`, `match`, `match_pipeline`, `PersonaContext`, `format_persona_body`, `build_extra_context` and `lint_skill_meta` are no longer documented as public API; the modules that define them stay, with no stability promise. Migration: `list_personas` is now imported from `mltgnt.persona` (`from mltgnt.persona import list_personas`), and `load_schedule_jobs` from `mltgnt.scheduler` (`from mltgnt.scheduler import load_schedule_jobs`); the old submodule imports still work.
- `mltgnt.media` no longer imports `PendingStore`, `strip_status_lines` or `is_approval`; `from mltgnt.media import ...` of these names raises `ImportError`. README no longer documents `mltgnt.media._core` as an import path. Migration: import media names only from `mltgnt.media` (its `__all__`); import `is_approval` from `mltgnt.config.language`; `PendingStore` and `strip_status_lines` are internal and have no supported import path.
- `thread_queue.THREAD_QUEUE_DIR`, `session_store.configure_paths` and `dispatch_preflight.utc_now` / `build_thread_tail` / `SKILL_ESTIMATE_THREAD_TAIL_CHARS` were removed. Conversation storage paths now have a single source, the active `ConversationConfig`. Migration: call `mltgnt.conversation.configure(ConversationConfig(queue_dir=..., sessions_dir=..., ledger_dir=..., thread_index_dir=..., thread_persona_path=...))` instead of setting `thread_queue.THREAD_QUEUE_DIR` or calling `session_store.configure_paths`. The `dispatch_preflight` aliases have no replacement because they were never part of the documented API.

### Changed

- Store markers (`.memory-format.json`, `.conversation-format.json`) are now written with `ghdag.io.atomic_write_text` through `mltgnt._atomic_write`, so they keep the mode of an existing file; a new marker gets `0o666 & ~umask`. `mltgnt._atomic_write.atomic_write_text` delegates to the ghdag helper and restores the mode.
- mltgnt now imports `extract_uuid` from `ghdag.io` and requires `ghdag>=0.167.0`; the public-surface convention test now rejects ghdag import paths deeper than `ghdag.<package>`.
- Invalid schedule YAML now raises `ScheduleConfigError` (a `ConfigError` and `ValueError`) from `load_schedule_jobs` and `ScheduleJob.from_dict`: code `SCHEDULE_UNKNOWN_KEY` with an `Allowed: ...` hint for unknown top-level or job keys, and `SCHEDULE_INVALID` for broken YAML, wrong types, missing required job keys and other invalid values. `PersonaScheduler` no longer re-wraps these as `CONFIG_INVALID`, so `mltgnt schedule run-once` prints `error[SCHEDULE_UNKNOWN_KEY]` with the hint (exit `2`). Existing `except ValueError` handlers keep working.

### Added

- `HubMediaConfig.rooms` items may now be `{"name": ..., "auto_reply": bool}`. For a room with `auto_reply: false` the hub subscriber runs the `on_inbound` hooks and starts no turn (`MediaBridge.handle_event(event, *, auto_reply=True)`). `HubMediaConfig` gains `no_reply_rooms` and `auto_reply(room)`; the hub server config is unchanged.
- `mltgnt.memory` now exposes `to_storage_datetime`, `DEFAULT_COMMIT_DEBOUNCE_SEC`, `flush_memory_commits` and `judge_for_discover` (alongside `format_timestamp`, `entry_to_json`, `parse_jsonl`), and the new `mltgnt.memory.scoring` module exposes `score_entries` and `ScoredEntry`. `import mltgnt.memory` still does not load numpy; `mltgnt.memory.__all__` is unchanged.
- `mltgnt schema show hub-server-config` prints the new bundled JSON Schema for the hub server YAML (`src/mltgnt/schemas/hub-server-config.schema.json`). `mltgnt schema show skill-frontmatter` is unchanged.
- `mltgnt schema show persona-frontmatter` prints the new bundled JSON Schema for persona Markdown frontmatter (`src/mltgnt/schemas/persona-frontmatter.schema.json`). It describes shapes only; `parse_fm` and `load_persona` behave as before.
- `mltgnt schema show schedule` prints the new bundled JSON Schema for schedule YAML (`src/mltgnt/schemas/schedule.schema.json`). It describes shapes only; `load_schedule_jobs` / `ScheduleJob.from_dict` behave as before.

## v0.156.0 - 2026-12-24

### Breaking changes

- `THREAD_PERSONA_TTL_DAYS` is no longer read. If it is set in the environment, `thread_persona_store.ttl_days()` (and therefore `thread_persona_store.load()`) raises `ConfigError` with code `ENV_REMOVED`. Calling `ttl_days()` without `mltgnt.conversation.configure()` and with the variable unset raises `NotConfiguredError`. Migration: unset `THREAD_PERSONA_TTL_DAYS` and set `ConversationConfig.thread_persona_ttl_days` via `mltgnt.conversation.configure()`.
- CLI usage errors (unknown option, missing required argument) on any subcommand print `error[USAGE_INVALID]` and a `hint: run '<command> --help'` line instead of the argparse usage text (exit `2`). `mltgnt memory migrate` reports `CONFIG_INVALID` for an unknown `--timezone` and for an unreadable or non-object `--titles` file with exit `2` (was `1`). Migration: scripts that parse argparse usage text or check exit code `1` for these cases must match `error[CODE]` lines and exit `2`.
- `WorkLoopOutcome` is now frozen, its `status` is a `WorkLoopStatus`, and an unknown status raises `ValueError`. Migration: build a new `WorkLoopOutcome` instead of assigning fields, and pass a `WorkLoopStatus` value (plain strings equal to a member still work).

### Added

- Patrol proposals that need approval also post a stamp question in the patrol thread when the scheduler media client supports reactions; register `mltgnt.patrol.asks.patrol_reaction_hook` on `HookRegistry.on_reaction`. Text approval in the thread is unchanged and remains the fallback when stamps are unavailable.
- Scheduled LLM skill jobs whose skill body has no `$ARGUMENTS` and no positional `$0`, `$1`, ... placeholder now get the joined `action_args.argv` appended to the prompt in an `## Arguments` section (before `## Upstream output`), instead of silently dropping the arguments.
- New `ConfigError` subclasses in `mltgnt.exceptions`: `system_default_engine` raises `EngineConfigError` (code `DEFAULT_ENGINE_INVALID`) for an unknown `MLTGNT_DEFAULT_ENGINE`, and `thread_queue`, `session_store` and `thread_persona_store` raise `NotConfiguredError` (code `CONVERSATION_NOT_CONFIGURED`) before `mltgnt.conversation.configure()`. Both carry a hint and still subclass `ValueError` / `RuntimeError`, so existing handlers keep working.
- `load_server_config` raises `ConfigError` with code `HUB_UNKNOWN_KEY` and an `Allowed: ...` hint when hub server settings YAML contains unknown top-level or `guard` keys.
- `mltgnt.agent` exports `WorkLoopOutcome` and `WorkLoopStatus` (`StrEnum`: `IMPL_DONE`, `IMPL_FAILED`, `BLOCKED`).
- Vulnerability reporting policy (`SECURITY.md`).

### Changed

- CI and Release workflows declare a read-only default `GITHUB_TOKEN` (`contents: read`); only the Release workflow's `release` job requests `contents: write`.
- Scheduler state files and memory/conversation store writes (semantic supersede, dream JSON, reflect state, episode archive, memory migrate, turn sessions, session compaction) now use a unique temporary file per write instead of a fixed sibling `.tmp` name.
- Scheduler skill and patrol action warnings (audit write/append failures, memory append failures, and invalid `action_args.task_timeout_sec` values) now log `WARNING` records to `mltgnt.scheduler.actions.skill` and `mltgnt.scheduler.actions.patrol` instead of printing to stderr.
- Patrol target separators, skill catalog first sentences, artifact URL extraction and declaration lines now recognize commas, full stops, middle dots and brackets of any script by Unicode property instead of fixed code point lists. Results for the previously handled characters do not change.
- `mltgnt run` no longer refuses to start when a daemon that was killed without a clean shutdown left its PID file behind and the recorded PID now belongs to an unrelated process (common in containers). `PidLock` now holds an exclusive `fcntl.flock` on the PID file, which the OS releases when the process exits; the PID in the file is informational. Without `fcntl` the previous PID-probe check is kept.
- `mltgnt conversation migrate` reports a store write failure as `error[CONVERSATION_STORE_WRITE_FAILED]` with a hint (exit `2`) instead of a traceback, and prints unreadable entries and key collisions as `error[CONVERSATION_KEY_UNREADABLE]` / `error[CONVERSATION_KEY_COLLISION]` lines with a hint.
- `mltgnt memory migrate`, `mltgnt memory dream forget` and `mltgnt skill catalog` report failures as `error[CODE]` with a hint (`MEMORY_STORE_NOT_FOUND`, `DREAM_NOT_FOUND`, `DREAM_CATEGORY_NOT_FOUND`, and the catalog build error's own code, exit `1`).

### Removed

- Environment fallback for thread persona TTL via `THREAD_PERSONA_TTL_DAYS` (see **Breaking changes**).

## v0.155.1

- The history of this repository starts at this version; earlier changes are not recorded here. The test suite is being rewritten and is not included yet.
