# Changelog

## Unreleased

### Breaking

- `ops.skills: []` now means "no skills" in chat turns and scheduled `skill` jobs (before: all skills; a scheduled job now gets only the commands of the skill it runs). `PersonaFM.skills` is now `list[str] | None`: `None` when the key is absent (before: `[]`). Migration: remove the `skills` key to keep all skills; code that reads `PersonaFM.skills` must handle `None`.
- Values that were accepted are now rejected when the object is built. `RunEvent` and `SpacePersonaEntry` with an unknown word (`RunEvent` `kind` / `phase`) raise `ConfigError` (`CONFIG_INVALID`); pass one of the words listed in the hint. `HubMessage` and `HubRevision` with an unknown `kind` or `status` raise `HubMessageError` (`HUB_MESSAGE_INVALID`); pass a listed `kind` and a `Status` value or `None` (received rows and post bodies still keep an unknown `status` string). `ConversationConfig` and `MemoryConfig` with a negative number field raise `ConfigError` (`CONFIG_INVALID`); pass 0 or a positive number, or `None` where the field allows it. `MediaConfig` and its subclasses (`HubMediaConfig`, `SlackMediaConfig`, `WebChatMediaConfig`) with a negative `progress_min_interval_sec`, and `WebChatMediaConfig` with a negative `max_upload_bytes`, raise `MediaConfigError` (`MEDIA_CONFIG_INVALID`); pass 0 or a positive number.
- A skill whose `side_effects.writes` has an entry starting with `/` or `~` was loaded with a `skill lint warning` before; it is now not loaded (`skill lint failed ... V17`) and `mltgnt skill lint` exits 1. Migration: write the path relative to the host root, without a leading `/` or `~` (for example `/notes/out.md` → `notes/out.md`).
- `HookRegistry` hooks `on_inbound` and `before_dispatch` only notify now: `OnInbound = Callable[[MediaEvent], None]`, `BeforeDispatch = Callable[[TurnInput], None]`, and `run_on_inbound` / `run_before_dispatch` return `None`. Every hook runs in registration order. A hook that raises is logged and ignored, so a raising `on_inbound` hook no longer stops the turn. A hook that returns `True` (`on_inbound`) or a changed `TurnInput` (`before_dispatch`) logs an error and has no effect. Migration for `on_inbound`: before, `return True` to skip the turn; after, do not call `handle_event` for that event, or call `handle_event(event, auto_reply=False)`. Migration for `before_dispatch`: before, `return replace(turn, text=...)`; after, change the input inside `TurnHandler.handle`.
- `PersonaTurnHandler(before_llm=...)` is removed; passing it (even `None`) raises `ConfigError` (`CONFIG_INVALID`). Migration: check the turn before calling `handle()` and return your own `TurnResult`.
- Persona frontmatter and schedule YAML are now checked against the value types of their JSON Schemas at load time, so definitions that load today can be rejected (`PERSONA_INVALID` / `SCHEDULE_INVALID`, with the key path and a hint). Fix them by correcting the type (for example `ops.skills` must be a list of strings, `spec_version` a string, `chain_every_run` a bool, `interval_minutes` a whole number) or by removing a key set to `null` (for `depends_on`, `jobs`, `action_args` and the other keys, leave the key out to use the default); `every_week_on: ""` is no longer daily. A non-UTF-8 persona file, or one without frontmatter, with frontmatter that is not a mapping, or with broken YAML, raises `PersonaValidationError` naming the file; an alias lookup skips such a file with a warning naming the file, and loading the file by its own name raises the error. A non-string key gives `PERSONA_UNKNOWN_KEY` / `SCHEDULE_UNKNOWN_KEY`.
- An enabled schedule job whose `depends_on` names an unknown or disabled job is now rejected when the schedule loads (`SCHEDULE_INVALID`, naming both jobs, with a hint), by `load_schedule_jobs`, `PersonaScheduler(jobs=[...])`, `reload_jobs`, `start_background` and `run_once`. Before, the dependent waited forever. Migration: correct the id in `depends_on`, enable the upstream job, or remove the dependency.
- `memory_reflect` jobs whose `action_args.personas` or `exclude` name a persona that does not exist now fail with `USAGE_ERROR` (before: the names were ignored, and a job naming only unknown personas ended ok with "applied 0"). Migration: remove or fix the unknown names.
- `read_dream` raises `DreamInvalidError` (`DREAM_INVALID`, in `mltgnt.memory.dream.api`) for a `dream.json` that exists but cannot be read or parsed (before: `None`). Migration: catch `DreamInvalidError` (or `MltgntError`), or move the broken file away.

### Added

- Patrol `action_args.approvers` (list of author ids): only listed authors can approve or cancel a patrol action, by stamp or text reply. `ack_reply` / `ack_reply_result` take an optional `author` keyword; `PatrolReply.author` and `PatrolApproval.approvers` are stored. Without the key, behavior is unchanged and the scheduler logs one warning per job.
- `session_compact.compact(route=...)`: a list of `(engine, model or None)` pairs that mltgnt calls through ghdag (600-second timeout); a failed call raises `DependencyError` and leaves the log unchanged. `route=` with `llm_call=` or an empty `route` raises `ConfigError`. `call_llm(route=...)` in `mltgnt.bridges.llm_adapter` forwards a whole route.
- Newly public modules and names (each module has `__all__` and a README row): `mltgnt.skill.signals` (`SignalSplit`, `StatusSplit`, `format_status_line`, `split_signals`, `split_status_lines`), `mltgnt.skill.catalog` (README row), `mltgnt.routing.channel_router` (`find_observers_in_space`, `resolve_persona`), `mltgnt.conversation.migrate` (`MigrateReport`, `migrate_stores`), `mltgnt.persona.frontmatter` (`split_yaml_frontmatter`), `mltgnt.bridges.permission` (`persona_permission`, `assemble_job_permission_if_roots`), `mltgnt.bridges.ghdag_bridge` (`run_job`, `run_job_with_reply`, `strip_reply_block`), `mltgnt.media.slack.inbound`, `mltgnt.media.slack.history`, `mltgnt.media.slack.mrkdwn`, `mltgnt.media.slack.media_store`, `mltgnt.interfaces.hub.HUMAN_PERSONA_AUTHOR`, and `mltgnt.media.MediaReaction`. README "Public API" now lists the supported names in `| Module | Names |` tables and the names that are in `__all__` only for other mltgnt modules in a new `| Module | Internal names |` table (not supported, may change in any minor release); the Public API Stability module list and `llms.txt` list the same modules.
- `skill` scheduler action: new `action_args` key `persona_weight`. `light` puts only the persona's `## Light` section into the prompt (fallback to the default text with a warning when the section is missing or empty); any other value, `light` without `persona`, or `light` on a script skill is a `USAGE_ERROR`. `Persona.format_prompt` gains `light_only` and `mltgnt.skill.run` gains `persona_weight`.

### Changed

- `split_yaml_frontmatter` is annotated `-> tuple[dict[str, Any] | None, str]`; runtime behavior is unchanged.

### Fixed

- `memory_reflect`: a failed write to the semantic store is no longer sent back to the LLM as a reply problem (one call, a recorded failure, `REFLECT_FAILED` naming the store file); a persona file that exists but cannot be loaded fails that persona with its reason instead of running on the default engine; an error for one persona no longer ends the job for the personas after it (they run, and the job ends with `REFLECT_FAILED`).
- `memory_dream` no longer overwrites a broken `dream.json` (`DREAM_INVALID`, file unchanged), and reports a failed engine call as `DREAM_FAILED` with the engine's failure code and reason.
- A running marker left by an earlier process with the same process id (for example after a container restart) no longer blocks its job for good: markers carry a per-process token (format version 2), and one with the current pid but another or no token is stale.
- A run killed while a job was running is now settled at the next start: an error is logged, one notice (`PROCESS_ENDED`) is posted, and a job that writes daily marks gets a `failed/` mark for the date of that run. `interval`, `chain_every_run` and `run_once` runs are reported without a `failed/` mark.
- A `scheduled` job whose minute passed without a start (scheduler down, late tick, held back by a dependency, restart after midnight) now leaves a `missed/` mark and a warning and follows `on_window_missed`; it is not run late. A new `known/` state directory records when each job was first seen, so nothing is reported for the first start or a new or moved job.
- A dependent in another time zone, or one whose upstream run crossed midnight, now finds the upstream mark under the date the upstream wrote it and runs exactly once per upstream run. A `chained` job settles one key date per upstream run.
- An error while skills are discovered during a reload (for example an unreadable skills directory) is logged and the previous jobs and skills are kept, instead of ending the scheduler thread.
- With `--json`, the four commands that take it now print the error as one JSON line on stdout (`{"error": {"code", "message", "hint"}}`) as well as on stderr, and a titles file that is not UTF-8 is reported as an error instead of a traceback.
- An unknown persona name or alias, a missing persona file and a missing persona directory now raise `PersonaNotFoundError` (code `PERSONA_NOT_FOUND`, always with a hint listing the available personas or naming `persona_dir`). It subclasses `FileNotFoundError`, so existing handlers keep working.
- Turns appended while `compact()` rewrites a conversation log, or while another compaction of the same conversation runs, are no longer lost: `append_turn()` now takes the same sidecar lock as `compact()`, and an overlapped compaction skips with a `session_compaction_skipped` audit record (`reason: log_changed`).
- `load_persona_phrases` keeps list values of `ops.phrases` (the non-blank string items) instead of dropping them.
- `commit_paths` checks `git add`: a failure such as a present `index.lock` is logged at error level with the git message instead of ending silently as "nothing to commit", and paths already staged as deleted no longer break the add.
- `snapshot` reports the new path of a staged rename (and the old path as removed), so a renamed note is committed.
- Patrol approval: `is_approval` is true only when the text consists of approval words alone, so "not ok", "I do not approve this" and "is this ok?" no longer approve; `new_approval_id` avoids ids that match an approval or cancel word.
- Patrol runs an approved action at most once: the approval becomes `running` before the action, a run that stopped in the middle is set to `failed` with an "interrupted" message instead of running again, and a failing result post is logged without changing the status. The approval status `running` is new.
- A stamp on a patrol question whose approval was already settled by a text reply is ignored instead of showing "Chosen: ...".
- A failing speak skill now fails the patrol job with its code and records reason `speak_error` instead of ending `ok` with `reply_invalid`.
- Hub client and subscriber: a response cut off midway (`http.client.HTTPException`, e.g. `IncompleteRead`) is treated as a transport failure, and an exception from a poll no longer ends the `hub-subscriber` thread; it is logged and retried with backoff.
- `HubClient.post` ties the retry message id to the message (bounded, 64 entries), so a lost response no longer makes every later post with different text fail with 409.
- Hub server: two hosts in `token_env` that resolve to the same token now raise `ConfigError` at `load_server_config` and `create_app` instead of the last host silently winning.
- Inbox offsets advance only past replies that were applied, so a reply that raises is no longer lost; it is warned about and retried.
- An interrupted turn is recovered after a restart even when the new process has the same process id, and one failing in-flight recovery no longer stops the recovery of the others.
- An unreadable pending record is reported with a warning that names the file.
- `SlackClient.post` returns `None` when a later chunk of a long reply fails, so the message is marked failed (a retry can repeat the first part).
- An unexpected error during a turn or a result delivery no longer leaves the conversation running, and the pending result is kept for a retry.
- The Web Push worker keeps running after an error in one channel, keeps notifying the other channels, and logs a repeating error once.
- A scheduled `turn` job whose turn failed (for example `TIMEOUT`) is now a failed job: `TurnResult` has a new `error` field, set by `PersonaTurnHandler` on every failure path, and the `turn` action returns a failed outcome instead of posting `(error: ...)` as the report.
- A report that could not be posted no longer leaves a `done/` mark: the job is settled as failed with `POST_FAILED`, the text is kept under `<state_dir>/unsent/`, an error is logged, and dependents do not start.

## [0.158.2] - 2027-01-01

### Fixed

- Recovery after a restart no longer posts a raw `mltgnt-tool` block as the answer: it posts the interrupted notice and marks the messages failed. The recovered reply and the notice now carry the persona display name and icon, and are posted again without them when the client rejects them.
- media: recover interrupted turns without posting tool blocks and with persona display

### Changed

- README explains `PersonaTurnConfig.permission` for chat turns
- readme: explain PersonaTurnConfig.permission for chat turns

## [0.158.1] - 2026-12-30

### Changed

- `post_approval_ask` leaves out an action line that renders to an empty string, so setting `chat_approval_action_line` and `chat_approval_action_payload_line` to `""` no longer leaves empty lines between the heading and the choices. The default texts and the stored declarations are unchanged.
- scheduler: list SCHEDULE_STATE_UNWRITABLE in the error code table

### Added

- `resume_approved_asks` (`mltgnt.skill.chat_approval`): an approved chat question now keeps a progress record, so after a restart the host can finish the run. Only lines without an outcome run, a line that was running at the stop is shown as interrupted, an expired question posts what did not run, and a per-question lock keeps two runs apart. `LanguagePack` gains `chat_approval_interrupted_line` and `chat_approval_resume_expired_line`. Questions answered before this change are left alone.
- `mltgnt schedule run-once --chain` and `PersonaScheduler.run_once(chain=True)` also run the `chain_every_run` jobs that depend on the job, with its output, and wait for them. `run_once` now claims the running marker exclusively (new `RunningMarker`, `pid_alive`, `SchedulePaths.claim_running`, `read_running`, `release_running`), so two calls cannot run the same job at once and the live scheduler skips a job another process is running. `start_background` keeps markers of live processes and removes only those of finished or unreadable ones. The `SCHEDULE_JOB_NOT_FOUND` hint lists the valid job ids. When the state directory is not writable, `run_once` raises a `MltgntError` with code `SCHEDULE_STATE_UNWRITABLE`.
- Opt-in follow-up turn after a chat approval: declaration key `continue_turn` (needs `approval: true`; invalid use raises `DeclarationError`), new `MediaBridge.start_turn(space, thread, text, *, persona_id=None, key)` returning `"ran"`, `"queued"` or `"failed"`, `start_turn=` of `chat_approval_reaction_hook` and `persona_id=` of `post_approval_ask`. When every line ran, the hook starts one turn instead of posting the result text; without `start_turn`, on failure, or when a line failed it posts the result as before. `LanguagePack` gains `chat_approval_follow_up_text` and `chat_approval_follow_up_line`. Approvals stored before this change still run.
- `TurnResult.posted_message_id` (only for `kind="reply"`): a handler that already posted the reply returns its id, and `MediaBridge` does not post `text` again but records it in the history, marks the message done and runs `after_post`. `post_ask` and `post_approval_ask` take `extra=` (such as the persona display name and icon) and pass it to `client.post` only when set; `post_approval_ask` stores it so the "not run" notice and the result after approval use it too. Approvals stored before this change stay readable.
- turn: let a handler return an already posted reply; add extra to approval posts
- skill: continue the conversation after a chat approval
- scheduler: let run_once act as an outside trigger with --chain and an exclusive running marker
- skill: resume approved chat questions whose run stopped before delivery

### Fixed

- skill: leave empty action lines out of the approval question
- scheduler: report an unwritable state directory from run_once as a MltgntError
- skill: bind the resumed ask with partial so mypy can infer the runner callable
- skill: import file_lock from mltgnt.config instead of ghdag
- skill: define resume test helpers locally instead of importing from tests
- skill: treat only a failed lock as running elsewhere and skip the expired note when every line ran

## [0.158.0] - 2026-12-29

### Breaking changes

- `PersonaScheduler(actions={...})` is removed; passing it raises `ConfigError` (`CONFIG_INVALID`). A schedule `action` must now be one of `noop`, `skill`, `turn`, `patrol`, `memory_dream` or `memory_reflect`; any other value fails at load with `ScheduleConfigError` (`SCHEDULE_INVALID`) and the schema `action` is an enum. Before: `PersonaScheduler(actions={"health_check": fn})` with `action: health_check`. After: a script-only skill `health-check` run with `action: skill` and `action_args: {skill: health-check}`. `ActionFn` is no longer imported by `mltgnt.scheduler`.
- mltgnt's own job records (patrol decisions and approvals, `memory_reflect`, session compaction, skill audit lines) are now appended to `<repo_root>/jobs/mltgnt-records.jsonl` (session compaction: `sessions_dir.parent / "mltgnt-records.jsonl"`) instead of `audit.jsonl`, so `audit.jsonl` holds only ghdag's lines. Set `SchedulerConfig.records_path` or `ConversationConfig.audit_path` to choose another file. Readers of these lines must read `mltgnt-records.jsonl`; old lines in `audit.jsonl` are not moved.
- Four function arguments are removed; passing any of them raises `ConfigError` (`CONFIG_INVALID`) with a hint naming the replacement. `PersonaTurnHandler(enqueue=...)`: mltgnt always runs the turn job itself; use `before_llm` for a scripted reply. `PersonaScheduler(notify_channel_resolver=...)`: pass `persona_channels={...}` and `default_channel=...`. `PersonaScheduler(declaration_context=...)`: pass `declaration_values={...}`. `SkillConfig(requires_skip_message=...)`: set `notify_requires_skip=False` to turn the notice off; the default notice text stays. The error code `SKILL_REQUIRES_SKIP_CONFLICT` is removed with the "cannot set both" checks.
- `mltgnt.patrol.replies.drop_before` is removed (it was in `__all__`). Migration: delete old `YYYY-MM-DD.jsonl` inbox files in the host. The internal modules `mltgnt._llm_reply` and `mltgnt.bridges.audit_adapter` and the unexported `mltgnt.memory.dream.api.read_global` are also removed.
- `mltgnt.agent.work_loop`, `plan`, `reflexion`, `_runner` and `_parse` are removed, with the names `run_work_loop`, `GhdagSkillRunner`, `SkillRunner`, `WorkLoopConfig`, `WorkLoopDeadline`, `WorkLoopOutcome`, `WorkLoopStatus`, `build_plan_prompt`, `is_plan_prompt`, `parse_plan`, `LLMCaller`, `ToolExecutor`, `AgentRunner`, `AgentResult` and `RetryConfig`. `mltgnt.agent.__all__` is now empty. Migration: conversations use `PersonaTurnHandler` (`mltgnt.agent.persona_turn`); work with a fixed order of steps uses a ghdag workflow; tool executors such as `MemoryToolExecutor` keep the shape `(tool_name, tool_args) -> str`.
- `PersonaScheduler` no longer accepts `append_memory_fn=`; passing it raises `ConfigError` (`CONFIG_INVALID`). Migration: pass `record_memory=True` with `memory_config=MemoryConfig(...)`; mltgnt then writes the user and assistant entries through `append_memory_entry`.
- `PersonaScheduler` no longer accepts `default_slack_post_kwargs=` (use `default_post_kwargs={...}`) or `persona_post_kwargs_resolver=` (use `persona_post_display=True`), and `PersonaScheduler.register_action(name, fn)` is gone (run a skill with `action: skill`). `PersonaTurnHandler` no longer accepts `resolve_persona=` (use `PersonaTurnConfig(persona=..., persona_by_space={...})`), `memory_dir=` (use `PersonaTurnConfig(memory=MemoryConfig(...))`, and `TurnInput(record=False)` for a turn that must not be recorded) or `episode_id=` (use `TurnInput(message_id=...)`). Passing or calling any of them raises `ConfigError` (`CONFIG_INVALID`) with a hint naming the replacement.
- `MLTGNT_DEFAULT_ENGINE` is no longer read. `system_default_engine()` always returns `SYSTEM_DEFAULT_ENGINE` and raises `EngineConfigError` (code `ENV_REMOVED`) when the variable is set to a non-blank value. Migration: unset `MLTGNT_DEFAULT_ENGINE` and set `ops.engine` in each persona definition that should use another engine.
- `mltgnt.skill.loader.load` now raises `SkillLoadError` (code `SKILL_UNKNOWN_KEY`) for unknown top-level SKILL.md frontmatter keys; the hint names the closest allowed key. `discover` logs and writes the hint to the diagnostics JSON. Migration: fix the key, or move host-specific data under top-level `extensions`.
- A job id that appears twice in the schedule (within one file or across files) now raises `ScheduleConfigError` (`SCHEDULE_INVALID`) naming the id and both files. Migration: rename or remove one of the two jobs.
- `on_inbound` hooks: an exception from a hook used to be logged and the turn started if no other hook returned `True`. Now all remaining `on_inbound` hooks still run, the event counts as handled and no turn is started; one error record names the hook, the exception, the conversation id and the message id. Migration: the part of a hook that decides whether an event is for it should not raise; catch errors that should not stop the turn inside the hook.

### Other changes

- New `mltgnt.skill.chat_approval` (`post_approval_ask`, `chat_approval_reaction_hook`, `chat_approval_store`, `ChatApprovalPost`, `CHAT_APPROVAL_LIFETIME`): the `approval: true` declarations of one chat reply become one reaction question, and an approve reaction from the audience runs them once. `LanguagePack` gains ten `chat_approval_*` fields with English defaults.
- A scheduled `skill` job without `permission` now also gets the commands (and their `requires` tools) of the skill it runs, next to those of the persona's listed `skills`. Chat turns are unchanged. A persona without a `skills` list still gets all skills.

- The PID-lock refusal of `mltgnt run` / `DaemonRunner.run` now names the PID file and, when readable, the PID of the holder, and carries a hint to stop the holder or pass a different `--pid-file`. The log line has the same text. `PidLock` gains `path` and `holder_pid()`. Error code (`DEPENDENCY_FAILED`) and exit code (`3`) are unchanged.
- `skill lint --json` now has hints for `V3`, `V13`, `V14`, `V17`, `V18`, `V19` and `LOAD`, and the `skill` value of `V18` and `V19` findings follows the passed directory instead of being absolute.
- The lower bounds are now `numpy>=2.3.2` and `scikit-learn>=1.7.2`, the lowest versions with Python 3.14 wheels; the old bounds had no installable release for any Python version that `requires-python` allows. CI job `lowest-deps` installs and tests exactly these versions.
- New `mltgnt.skill.load_script(path)` imports a skill script under `<skill>/scripts/` so that each skill's `_host` (and other sibling modules) stays separate in one process; `sys.path` and the sibling `sys.modules` entries are restored after the call. A missing file raises `SkillLoadError` (`SKILL_SCRIPT_NOT_FOUND`), a file not below a `scripts/` directory raises it with `SKILL_SCRIPT_OUTSIDE_SCRIPTS`.
- `PersonaTurnHandler(turn_context_skills=...)` limits which skills add `turn_context` text (intersected with the persona `skills` list; an empty collection runs nothing). `turn_context.run` scripts now get `MLTGNT_CONVERSATION_ID` and `MLTGNT_PERSONA`, set after the `task_env_deny` filter.
- `PersonaScheduler(event_receivers=...)` reports each successful scheduled post as `RunEvent(kind="scheduled_post")`; `RunEvent` gains the optional `job_id` field.
- New optional job key `daily_thread: <group name>` (needs `notify: post`): the first post of the day per group and space becomes the parent and later posts of the group that day reply to it. The day is the date in the job's time zone; a post that already has a thread keeps it. The parent id is kept in `state_dir/daily_thread/` and pruned after `state_keep_days`.
- SKILL.md frontmatter accepts `turn_context` (`run`, `body: never | with_output | always`). `PersonaTurnHandler` runs the command of each skill the persona may use and adds its output (and the skill body, by `body`) to the prompt of fresh and resumed turns, before the `extend_prompt` text. A failing command logs one warning and is skipped. `env_passthrough` is also accepted with `turn_context.run`, and `mltgnt skill lint` checks the script path.
- A skill declaration with `memory: true` (and `payload: text`, no `run`) makes a scheduled skill job store that line's payload in persona memory instead of the posted text; such a line needs no receiver. Invalid `memory` use raises `DeclarationError` with a hint, and `discover` now logs the hint of a parse error.
- `schedule_yaml` / `yaml_path` / `load_schedule_jobs` accept a directory: its direct `*.yaml` files are read in file name order and joined into one job list. Errors from a file in a directory start with the file name.

- The memory lock (`persona_memory_lock`) uses `flock` through `ghdag.io.file_lock`; a crashed holder no longer blocks writes because the operating system releases the lock. The `.lock-memory-<persona>` file stays in `chat_dir` (`append_memory_entry`) and in the memory store directory (`SemanticStore`) after release. If either directory is inside a git notes tree, add `.lock-memory-*` to its `.gitignore` (the pattern covers both), or the notes commit picks the file up once. A negative `timeout_sec` now makes one attempt instead of yielding `False` at once.
- `README.md` has a "Memory files" table that lists the files mltgnt writes in the memory directories and which ones to ignore in git.
- `MemoryConfig.lock_stale_threshold_sec` defaults to `None`, is ignored, and logs one warning per process when set. Migration: remove it.
- Upgrade note: processes running the old and the new version do not exclude each other on the same memory directory (one uses `O_EXCL`, the other `flock`), so restart all of them together.
- The ghdag lower bound is now `0.169.0`.
- Invalid hub identifiers, addresses, display fields, message rows and bodies, and revision bodies now raise `HubMessageError` (`HUB_MESSAGE_INVALID`, a subclass of `MltgntError` and `ValueError`) with a `hint`, instead of a plain `ValueError`. Messages are unchanged and existing `except ValueError` handlers still catch it.
- `post_ask` and `AskStore` argument errors now raise the new `AskInputError` (`ASK_INPUT_INVALID`, a subclass of `MltgntError` and `ValueError`, exported from `mltgnt.ask`), `SlackMediaConfig` with `chunk_max_chars <= 0` raises `MediaConfigError`, and unknown `extra` keys in `SlackClient.post` / `update` raise `MediaConfigError` with code `MEDIA_EXTRA_UNKNOWN_KEY`; each carries a `hint` (for `extra`, the allowed keys). Messages are unchanged and existing `except ValueError` handlers still catch them. `AskStoreError` stays for damaged ask files.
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
- `PersonaTurnConfig.persona` may be a `pathlib.Path`, `RewriteRequest` has an optional `then`, and `fallback` may be a callable.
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
- env: route environment reads outside media through mltgnt.env
- ghdag: use ghdag public cancel, engine-paused and done-code names
- persona: remove unused formatter and resolve modules
- media: remove Matrix references outside its package
- agent: remove unused deterministic_gate, dispatch_decision and dispatch_preflight modules
- media: share safe_asset_path, parse_event_id and _validate_identifier
- remove unused validate_tool_refs, slack_post_kwargs_from_meta and other dead code
- media: remove the Matrix medium
- skill: remove the unused matcher module and its helper types
- **Breaking:** routing: remove unused agentic_discover and judge_for_discover
- **Breaking:** memory: remove unused relevance, sufficiency and iterative read functions
- readme: reorder sections and remove repeated and historical text
- readme: rewrite intro parts from pyproject and add a test that runs the Quick Start
- readme: align Architecture and Extension Points sections with the code
- readme: align Configuration section with the code
- readme: remove rows for pipeline and skill I/O type check that no longer exist
- env: read media environment through mltgnt.env and reject unknown room keys with HUB_UNKNOWN_KEY
- readme: rewrite Scheduler jobs section to match the code
- readme: rewrite CLI Reference and Public API to match the code
- readme: mark signature listings as text and fold per-command exit codes into the exit code table
- readme: fix doubled period in skill lint paragraph
- readme: rewrite Error Reference, add Troubleshooting, and rewrite llms.txt to match the source
- cli: import fence checks from public package exports
- readme: point import guidance at public modules and check the tables against __all__
- agent: remove the unused work loop and rewrite the Quick Start around PersonaTurnHandler
- readme: list the files mltgnt writes in the memory directories
- **Breaking:** api: remove callable forms of post kwargs, persona routing, memory dir and episode id
- remove unused modules and helpers
- readme: document on_inbound hook exception behaviour
- readme: list missing __all__ names and SKILL_SCRIPT_* codes
- readme: fix trailing cell in SKILL_SCRIPT error code row
- readme: fix EventReceiver user, add script_loader row, correct urgent rules
- readme: add Concepts section on skills, status line, patrol and startup checks
- readme: explain memory, reflection, turn flow and restart recovery in Architecture
- skill: place chat_approval rows with the skill modules; test removed declaration

### Internal

- Added CLI tests for `mltgnt skill portable` and `mltgnt skill import-fence` covering stages, ledgers, import forms, malformed lines and configuration errors. Behavior does not change.
- Removed the unused module `mltgnt.skill.matcher` and its helper types in `mltgnt.skill.models` (`SkillMatchResult`, `MatchKind`, `make_rationale`, `rationale_kind`). Behavior does not change.
- Removed unused code that nothing in mltgnt called: `validate_tool_refs` and `_get_available_tools` (`mltgnt.skill.loader`), `slack_post_kwargs_from_meta` (`mltgnt.persona.frontmatter`), `is_name_shape` and `_NAME_SHAPE_RE` (`mltgnt.skill.signals`), `Synthesizer.synthesize_global`, `read_interval_last_fired` (scheduler state), `Persona.build_review_prompt`, `PersonaScheduler._find_job` and `MemoryEntry.same_thread`. Behavior does not change.
- Environment reads outside `media` go through `mltgnt.env`. A convention test rejects new `os.environ` / `os.getenv` reads elsewhere. Behavior does not change.
- `HubMediaConfig` and `WebChatMediaConfig` now raise `MediaConfigError` (a `ConfigError` and `ValueError`, code `MEDIA_CONFIG_INVALID`, hint `field: <name>`) for invalid field values, instead of a bare `ValueError`. The messages are unchanged and existing `except ValueError` handlers keep working.
- Patrol `quiet` settings and observations now raise `PatrolConfigError` (a `ConfigError` and `ValueError`, code `PATROL_CONFIG_INVALID`, hint `field: <name>`) instead of a bare `ValueError`. The messages are unchanged and existing `except ValueError` handlers keep working.

### Added

- media: raise MediaConfigError from media config validation
- config: add hints to ConfigError raised by skill, notes commit and host roots config
- patrol: raise PatrolConfigError with field hints for quiet config and observation
- errors: add hints to PersonaScheduler, PersonaTurnHandler and schedule run-once ConfigError
- memory: stamp dream summary updated_at in the scheduler time zone
- memory: list imported names in __all__ of memory format, commit and dream modules
- memory: list imported names in __all__ of remaining memory and session modules
- config: list imported names in __all__ across the package and add a whole-package convention test
- io: write four remaining files atomically and report os.O_EXCL in the ghdag.io convention test
- api: drop internal helpers from public exports and remove PersonaTurnHandler should_record
- hub: raise HubMessageError with code and hint for invalid hub envelope fields
- skill: remove MLTGNT_DEFAULT_ENGINE and reject unknown frontmatter keys on load
- scheduler: remove append_memory_fn from PersonaScheduler in favor of record_memory
- memory: use flock via ghdag.io.file_lock for the persona memory lock
- scheduler: load a directory of schedule files and reject duplicate job ids
- skill: let a declaration with memory: true replace the text a scheduled job records
- scheduler: add daily_thread job key to group a day's posts in one thread
- skill: add turn_context frontmatter that adds text to each conversation turn
- scheduler: report scheduled posts to event_receivers as RunEvent
- skill: add load_script to import skill scripts with per-skill sibling modules
- skill: add turn_context_skills allow list and conversation env for turn_context scripts
- ci: raise numpy and scikit-learn lower bounds and test them in lowest-deps
- ask: raise AskInputError and MediaConfigError with hints for argument errors
- **Breaking:** config: remove enqueue, notify_channel_resolver, declaration_context and requires_skip_message arguments
- skill: add lint hints for V3/V13/V14/V17/V18/V19 and LOAD, unify skill path
- daemon: name PID file and holder PID in lock refusal error
- **Breaking:** scheduler: write mltgnt job records to mltgnt-records.jsonl
- scheduler: give scheduled skill jobs the commands of the skill they run
- **Breaking:** scheduler: reject custom actions; unknown action fails at load
- skill: refuse replies holding more than one mltgnt-tool block
- skill: approve chat-reply declarations by reaction question

### Fixed

- cli: name the failing flag in factory resolution errors
- conversation: report unreadable store directories as CONVERSATION_STORE_READ_FAILED
- conversation: wrap store planning read errors and align hints and docs
- hub: add hints to hub server config errors and handle non-UTF-8 files
- cli: add hints to skill and fence ConfigError and handle non-UTF-8 explain result
- cli: point unrecognized-argument hint at the called subcommand
- session_compact: skip compaction when the LLM returns an empty summary
- scheduler: report non-integer timeout/interval and non-UTF-8 schedule files as ScheduleConfigError
- skill: raise DependencyError with hints from catalog build failures
- conversation: raise NotConfiguredError with hint from thread_index and session_compact
- scheduler: reject wrong-typed id, enabled, depends_on, on_chain_failure and add hints to schedule errors
- memory: import file_lock via mltgnt.config to satisfy the L3 ghdag contract
- ci: launch pytest via console script and collect whole suite in affected-tests stage
- scheduler: annotate post extra kwargs as dict[str, Any] for mypy
- skill: pass the turn_context env deny list in from the agent layer
- media: treat an on_inbound hook exception as handled so no turn starts
- ask: import atomic_write_text from the layer below scheduler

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
