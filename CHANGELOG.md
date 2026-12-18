# Changelog

## Unreleased

## v0.154.4

### Added

- agent: resume persona turns across ghdag sessions (#10309)

### Fixed

- repair: pass resume fields explicitly to StepConfig for mypy (#10309)

## v0.154.3

### Added

- skill: add mltgnt skill import-fence command
- patrol: add reply inbox and thread reply recorder hook
- patrol: drain inbox replies during scheduled patrol runs
- scheduler: expose missing_declaration_receivers on PersonaScheduler
- ghdag_bridge: use TaskResult.final_body for success outcomes
- skill: allow hosts to suppress requires skip notifications
- memory: cap history and cross-thread recent text by char budget

### Changed

- logging: align media and memory logs with OSS LG rules (#10207)

### Fixed

- address CP2 review findings (#10198)
- address CP2 review findings (#10199)
- address CP2 review findings (#10207)
- repair: align caplog levels with DEBUG memory logging (#10207)
- logging: align agent/conversation/persona/routing logs with LG1–LG8
- address CP2 review findings (#10208)
- logging: align matrix/slack/webchat media logs with LG1–LG8 (#10216)
- address CP2 review findings (#10216)
- scheduler: align patrol and scheduler log levels with LG1-LG6
- logging: align skill catalog, loader, and matcher logs with LG1–LG8
- address CP2 review findings (#10217)
- repair: log media client post failures at WARNING so bridge owns ERROR (#10216)
- scheduler: rediscover skills on reload_jobs
- media: recover in-flight turns after daemon restart
- address CP2 review findings (#10250)
- webchat: show actions bar on touch tap instead of opening thread
- address CP2 review findings (#10279)
- webchat: validate VAPID keys in push_enabled (#10298)
- repair: pass final_body in dollar-names order mock TaskResult (#10307)
- address CP2 review findings (#10307)

## v0.154.2

### Changed

- scheduler: include procedure note bodies in the reflect success summary (sumipan/nexus#10153)
- deps: require ghdag>=0.164.2 for StepConfig cwd (#10113)

### Added

- skill: add git-backed skill catalog command
- skill: add mltgnt skill fence command
- skill: load SKILL.md commands and add lint V19
- config: add host roots and LLM job cwd (#10102)
- bridges: assemble persona job permissions from skill commands
- permission: add capability_tools mapping for MCP connector tools
- skill: add bundled SKILL.md frontmatter JSON Schema (#10132)
- memory: enforce mandatory caveat/commitment budget in reflection
- scheduler: include procedure note bodies in reflect summary

### Fixed

- address CP2 review findings (#10079)
- repair: construct StepConfig with explicit kwargs for mypy (#10102)
- address CP2 review findings (#10102)
- repair: resolve GhdagSkillRunner permission typing for mypy (#10104)
- address CP2 review findings (#10104)
- bridges: drop host commands from default file tool allowlist
- address CP2 review findings (#10114)
- address CP2 review findings (#10120)
- address CP2 review findings (#10132)
- address CP2 review findings (#10147)
- address CP2 review findings (#10153)

## v0.154.1

### Added

- skill: skip unsafe write snapshots and lint absolute paths
- skill: add V18 lint for unknown consumes producers

## v0.154.0

### Removed

- BREAKING: legacy job exit protocols (#9719). Migrate as follows:

| Removed | Use instead |
|---|---|
| `enqueue_and_wait` | `run_job` |
| `enqueue_dag` | `run_dag` (returns `list[Outcome]` in input step order) |
| `run_skill_action` | `run_skill` |
| `(ok, msg)` results of `ActionFn` and `SkillRunner` | `Outcome` (a tuple is now a `CONTRACT_VIOLATION` with `P5: action returned tuple`) |
| `OnExitPolicy` / `on_exit` | print `PIPELINE_STATUS: SKIPPED` and exit 0 |
| `read_pipeline_status` / `read_rejected` / `RunnerHooks.check_rejected` / `RunnerHooks.check_pipeline_status` | the `Outcome` of `run_skill` / `run_job` |
| `write_result_frontmatter` / `action_args.result_frontmatter` | none (result files are not rewritten) |
| bare-token and colon-suffix status markers | `PIPELINE_STATUS: <word>` on a trailing line; put the reason in the body |

- BREAKING: media: the unused plan approval gate. `mltgnt.media` no longer exports `PlanGate`, `PlanState`, `AWAITING_STATE`, `PENDING_KEY` and `expire_pending` (the `mltgnt.media._core.plan_gate` module is gone); `MediaConfig.approval_ttl_sec` and the `ProgressWatcher` arguments `on_plan_expired` / `wall_clock` are removed. There is no replacement: use `approval: true` declarations and patrol for approved work. `mltgnt.media.is_approval` stays and is now `mltgnt.config.language.is_approval` (sumipan/nexus#9428)
- BREAKING: agent: the unused tool action classifier. The `mltgnt.agent.action_classifier` module (`ActionClass` / `ActionClassifier`) is gone, `AgentRunner` no longer accepts the `classifier` argument (passing it raises `TypeError`), and tool trace entries no longer carry a `classification` key. There is no replacement (sumipan/nexus#9429)
- BREAKING: memory: the manual reflection collect / validate / apply API. `mltgnt.memory.reflect_job` no longer defines `build_collect_payload`, `validate_llm_payload`, `apply_from_payloads`, `COLLECT_VERSION` and `LLM_VERSION`; its `__all__` is `collect_new_episodes` and `load_reflect_state`. Use the `memory_reflect` schedule action instead (sumipan/nexus#9566)
- BREAKING: public names and modules no host uses (sumipan/nexus#9828). There is no replacement; no compatibility aliases are kept.
  - Deleted modules: `mltgnt.bridges.runner_hooks` (`RunnerHooks`, `TaskNotice`), `mltgnt.conversation.types` (`Attachment`, `HistoryMessage`, `TurnInput`, `TurnResult`; import them from `mltgnt.interfaces.turn`), `mltgnt.memory.triggers` (`forced_memory_tool`, `strip_trigger_words`), `mltgnt.memory.compaction` (`LlmCallError`), `mltgnt.media._core.enqueue_guard`, `mltgnt.media._core.watchers` and `mltgnt.media._core.progress`
  - Deleted from `mltgnt.media`: `enqueue_or_report`, `CATCHUP_STATES`, `DeliveryReconciler`, `ExecDoneHandler`, `ProgressWatcher`, `catchup_pending_on_startup`, `iter_pending_with_done`, `finalize_progress`, `ProgressState`, `summarize_tool_use_block`
  - Deleted names: `mltgnt.conversation.session_compact.load_turns_safe`; `mltgnt.conversation.session_store` `gc_sessions`, `invalidate_session`, `invalidate_ledger`, `record_ledger_entry`, `resume_supported`, `session_exists`; `mltgnt.conversation.thread_index` `lookup_result_path`, `set_post_content_writer`; `mltgnt.interfaces` `ChatInputBase`, `ChatOutputBase`; `mltgnt.interfaces.id_map.storage_key_from_conversation_id`; `mltgnt.media.slack.history.fetch_thread_messages`; `mltgnt.media.slack.mrkdwn.normalize_markdown_residual`; `mltgnt.memory` `MEMORY_DEDUPE_SCAN_BYTES`, `tail_utf8_bytes`; `mltgnt.skill.resolve_skill`
  - Removed from `__all__` only (still importable by name; `import *` results change): `mltgnt.agent` `AgentResult`, `AgentRunner`, `RetryConfig`; `mltgnt.conversation.session_compact` `audit_path`, `build_prompt`, `estimate_tokens`, `format_turns_for_prompt`; `mltgnt.conversation.session_store` `load_turns`, `lookup_ledger`, `session_path`; `mltgnt.conversation.thread_index.append_entry`; `mltgnt.conversation.thread_persona_store` `LOCK`, `compact`, `is_expired`, `ttl_days`; `mltgnt.conversation.thread_queue` `is_stale`, `thread_queue_config`; `mltgnt.daemon.DaemonRunner`; `mltgnt.interfaces` `Message`, `PersonaFMBase`; `mltgnt.interfaces.media.adapt_client`; `mltgnt.media` `PendingStore`, `is_approval`, `strip_status_lines`; `mltgnt.media.hub.server.serve`; `mltgnt.media.slack.client` `POST_EXTRA_KEYS`, `UPDATE_EXTRA_KEYS`, `split_text`; `mltgnt.media.slack.history` `extract_text_from_blocks`, `table_block_to_markdown`; `mltgnt.media.slack.media_store.ext_from_mimetype`; `mltgnt.memory` `MEMORY_DEDUPE_SCAN_LINES`, `MEMORY_TOOL_SPECS`, `MigrationGuardedMemoryToolExecutor`, `SemanticStore`, `assemble_entries_text`, `build_memory_gate`, `read_memory_by_relevance`; `mltgnt.memory.archive.archive_episodes`; `mltgnt.memory.dream` `DreamSection`, `DreamSummary`, `read_dream`, `write_dream`; `mltgnt.memory.episodes.append_turn_episodes` (still in `mltgnt.memory.__all__`); `mltgnt.memory.reflect_job.collect_new_episodes`; `mltgnt.memory.reflection.ReflectionParseError`

### Changed

- scheduler: P3/P4 (status line missing / unknown status) now fail script-only, `enable_pipeline` and LLM skills with `CONTRACT_VIOLATION`; `action_args.enforce_status_markers: false` turns the check off (#9719)
- skill: lint rules V15 and V16 are errors; skills that violate them are not loaded (#9719)
- scheduler: a successful job with an empty body no longer writes `Schedule task completed` to memory (#9719)
- bridge: `run_job` returns `Outcome.failed("INVALID_STATE", body)` when the output ends with `PIPELINE_STATUS: INVALID_STATE` (it already mapped `SKIPPED`) (#9719)

- scheduler: built-in actions (`noop`, `memory_dream`, `memory_reflect`, `turn`, `patrol`) return `Outcome`; patrol uses `run_skill(keep_approval_lines=True)` and `PersonaTurnHandler` defaults to `run_job` (#9791)
- scheduler: `run_skill` reads script-only (`run:`) and `enable_pipeline` skill output the same way as LLM skills (#9785):
  - a script that prints `PIPELINE_STATUS: INVALID_STATE` now returns `failed("INVALID_STATE", body)` instead of `ok(status="INVALID_STATE")`, so the schedule posts `Job failed`
  - declared declaration lines are stripped from the body; declarations with `run` are processed and run-less ones are returned on `Outcome.declarations`
  - a script-only skill that declares declarations now fails with `USAGE_ERROR` before the script starts when the host `declaration_context` fails or `needs` keys are missing
  - declaration lines after the status line no longer cause a missing-status warning (P3)
  - the pipeline route writes the P3/P4 warning to the audit once instead of twice
- deps: raise ghdag lower bound to 0.163.4
- readme: align ghdag install lower bound with pyproject.toml
- **Breaking:** persona: drop gemini from VALID_ENGINES; use claude, codex or cursor
- readme: align with #9428/#9429 API removals and patrol approval
- importlinter: include matrix in media implementation layers
- **Breaking:** remove unused public API names and modules (#9828)
- readme: document Outcome-based job exit protocol
- readme: align public API docs with #9828 exports
- skill: centralize status, rationale, and context protocol owners (#9900)
- **Breaking:** conversation: centralize reversible storage keys in id_map
- feat!(media): unify message ids as space:native
- skill: own status repair and $ARGUMENTS checks (#9958)

### Added

- scheduler: migrate built-in actions to Outcome protocol
- scheduler: unify run_skill output parsing across paths
- **Breaking:** scheduler: remove legacy job exit protocols
- media: remove unused PlanGate and related public API
- agent: remove unused ActionClassifier and classifier kwarg
- memory: drop manual reflect collect/validate/apply API
- patrol: expose ack_reply_result for approval-aware thread acks
- reflection: let LLM choose adds within MAX_ADDS (#9873)
- **Breaking:** bridges: hand orders to ghdag verbatim and append upstream sections
- interfaces: add message id helpers to id_map
- hub: centralize request body encoding in interfaces.hub
- language: unify cancel-request matching for media and queue
- hub: memory room cursors with reset and missed poll hints
- hub: centralize sender author and prefix formatting (#9954)

### Fixed

- cli: align skill lint stdout with error semantics (#9797)
- address CP2 review findings (#9791)
- address CP2 review findings (#9785)
- address CP2 review findings (#9719)
- address CP2 review findings (#9428)
- address CP2 review findings (#9429)
- address CP2 review findings (#9566)
- bridge: strip trailing status lines from run_job output and set Outcome.status
- address CP2 review findings (#9828)
- address CP2 review findings (#9836)
- address CP2 review findings (#9900)
- address CP2 review findings (#9898)
- address CP2 review findings (#9936)
- repair: narrow first_ts before to_message_id in Slack post (#9899)
- address CP2 review findings (#9899)
- address CP2 review findings (#9945)
- declarations: hash idempotency key for declaration input filenames
- address CP2 review findings (#9946)
- address CP2 review findings (#9949)
- slack: pass message_id to unreact in set_status (#9957)
- address CP2 review findings (#9958)
- patrol: reject a proposal only when the reply starts with a cancel word (#9960)

## v0.153.3

### Added

- skill: `Outcome` — structured skill run results with outcome codes and optional status/declarations
- bridges: `run_job` — enqueue and wait for a single DAG step, returning `Outcome`
- scheduler: `run_skill` — skill action boundary returning `Outcome` (script, LLM, pipeline, declarations)
- scheduler: `PersonaScheduler.declaration_receivers` — host hooks for run-less declaration delivery at startup
- skill: run-less declaration lines on `Outcome.declarations` for scheduled LLM skills
- cli: add `mltgnt skill lint` and `mltgnt skill explain`; warn on invalid status marker names (V15) and the reserved `PIPELINE_STATUS` declaration name (V16) (#9757)
- skill: reserved status word `PIPELINE_STATUS: SKIPPED`; `run_job` and `run_skill` map it to `Outcome.skipped("SKIPPED")` (#9708)
- scheduler: strip skill status markers from scheduled Slack posts
- skill: add lint and explain CLI for skill declarations
- scheduler: add Outcome, run_job, and run_skill boundary
- scheduler: map PIPELINE_STATUS SKIPPED to Outcome.skipped

### Changed

- scheduler: scheduled failure posts now include the tail of the job output
- scheduler: `PersonaScheduler.reload_jobs` warns once per job that `on_exit` is deprecated; print `PIPELINE_STATUS: SKIPPED` and exit 0 instead (#9708)
- keep scheduler comments in English for the no-CJK rule

### Fixed

- scheduler: deliver chained upstream output to LLM skill prompts without `$ARGUMENTS` (#9565)
- scheduler: strip trailing skill status lines from scheduled posts, memory and chained output; warn on missing or unknown status lines for script and pipeline skills (#9681)
- address CP2 review findings (#9681)
- address CP2 review findings (#9757)
- repair: rename signal split variable to satisfy mypy (#9705)
- repair: dedupe run_skill paths, audits, and shallow ghdag imports (#9705)
- address CP2 review findings (#9705)
- repair: satisfy SIM910 for memory_exclude_source_tags get (#9705)
- address CP2 review findings (#9708)

## v0.153.2

### Added

- scheduler: add memory_reflect action for per-persona reflection via DAG jobs (#9562)
- scheduler: expose in-flight jobs as state/running JSON files
- scheduler: repair missing status markers without rerunning skill (#9600)

### Changed

- scheduler: repair only the missing status marker line, including side-effect and fanout skills (#9600)

### Fixed

- media/slack: convert Markdown in SlackClient and pad mrkdwn markers (#9560)

## v0.153.1

### Added

- patrol: tag approval proposals with a short ID matched in replies (#9470)

## v0.153.0

### Added

- agent: extend PersonaTurnHandler host hooks for rewrites and memory
- **Breaking:** hub: reject unknown hub server YAML keys at load
- scheduler: retry once on missing PIPELINE_STATUS marker
- scheduler: reject unknown schedule YAML keys at load time
- memory: accept typed timestamps at episodic append entry
- **Breaking:** memory: switch storage to format version 2 with marker and migrate command (#9386)

### Changed

- ghdag_bridge: document text_only default for omitted permission
- conversation: drop module-level configure from __all__
- readme: align exports and v0.152.5 with main

### Fixed

- memory: unify episodic timestamp parse/write for persona turns
- memory: compare reflect episode cursors by parsed minute time
- webchat: read retained day files when crossing midnight
- thread_queue: safe inbox filenames and ordered drain (#9377)
- repair: narrow inbox JSON type before append for mypy (#9377)
- repair: run load_server_config tests without hub extra (#9191)
- repair: align schedule unknown-key handling with design (#9173)
- conversation: keep unknown session lines and tolerate bad JSONL (#9380)
- scheduler: pass chained upstream output to run skills via file
- CP2 review fix - restore conversation config state via monkeypatch
- CP2 review fix - align README export tables and module inventory with src
- repair: align README with exports, persona turn, and v0.152.5 gaps (#9403)
- CP2 review fix - add interfaces.id_map to module inventory and group persona_turn with agent
- patrol: match threaded replies by thread root id

## v0.152.5

### Added

- skill: gate declaration handlers behind approval flag
- patrol: propose approval-gated declarations and run on next tick
- agent: add host hooks to PersonaTurnHandler
- bridges: add RunnerHooks with TaskNotice notifications

### Changed

- llms: add patrol module and Host hooks section

### Fixed

- repair: narrow approval metadata types for mypy (#9313)
- keep legacy flat memory layout when creating persona memory dir
- align TaskNotice fields and runner hooks tests with design

## v0.152.4

### Added

- skill: skip scheduled jobs when requires are unmet

### Fixed

- issuesmith: pass junit_family=xunit1 for junit file attributes
- drop wall-clock timeouts from skill requires tests

## v0.152.3

### Added

- memory: honor commit_debounce_sec=None across memory writes

## v0.152.2

### Added

- patrol: default speak permission to text_only
- agent: parse last JSON block and report parse errors on retry (#9189)
- patrol: record timestamp on patrol_decision audit lines

### Changed

- testing: add T17 flaky-test policy
- readme: align with v0.152.1 API and empty package exports

### Fixed

- skill: treat scripts/ as present only when real files exist
- repair: cast fenced JSON block candidate for mypy (#9189)
- llm: normalize replies and mark unreadable skill/memory verdicts
- patrol: align PatrolStateError with MltgntError hierarchy

## v0.152.1

### Added

- scheduler: optional engine and model on patrol speak skill
- patrol: add cover_all reply contract validation

### Fixed

- slack: encode channel in inbound message_id for reactions

## v0.152.0

### Added

- skill: add SKILL.md `requires` and `missing_requires(skills, *, provided)` to report missing host capabilities (sumipan/nexus#9034)
- scheduler: add patrol action with rules, state, and reply contract
- skill: add requires frontmatter and missing_requires

## v0.151.2

### Removed

- media: remove the internal `MediaBridge._finalize` compatibility method after hosts migrated to `release` (sumipan/nexus#8956)

### Changed

- bridge: remove unused MediaBridge._finalize shim

## v0.151.1

### Added

- scheduler: add `PersonaScheduler(declaration_context=...)` so hosts can add keys to the declaration `context` of scheduled skill jobs; the context now also carries `persona_name` (sumipan/nexus#8901)
- scheduler: wire declaration_context for scheduled skill jobs

### Changed

- changelog: note PersonaScheduler declaration_context (#8901)

### Fixed

- memory: commit reflect job state and semantic updates
- memory: align reflection timestamps with remember format
- repair: resolve mypy no-redef for fired_at in run_skill_action (#8901)

## v0.151.0

### Added

- media: add `MediaBridge.release(space, conversation_id)` to release a conversation left `running` after a host restart and run its queued messages as the next turn; `_finalize` now delegates to it and stays until hosts migrate (sumipan/nexus#8776)
- media: add MediaBridge.release for stuck conversations
- config: export SkillConfig and set_skill_config in __all__

### Fixed

- media/memory: strip leading source-origin marker lines before posting replies or saving conversation memory (sumipan/nexus#8825)
- memory: keep tool traces and source tags out of prompt body
- memory,media: strip leading source markers before outbound use
- address CP2 review feedback

## v0.150.0

### Changed

- scheduler: a scheduled `skill` job for an LLM skill (no top-level `run`) no longer requires `action_args.persona`; without it the prompt is the substituted skill body (plus `## Context`) with no persona framing, the engine is `action_args.engine` or `system_default_engine()`, and the model is `action_args.model` or the engine default; `action_args.enable_pipeline` or a positive `action_args.memory_max_bytes` without a persona is rejected (`mltgnt.skill.runner.run` now accepts `persona=None`) (sumipan/nexus#8728)
- persona: loading a persona whose frontmatter has unknown keys now raises `PersonaValidationError` (code `PERSONA_UNKNOWN_KEY`, hint lists the allowed keys per section) instead of logging a warning; `ops.phrases` is now an accepted key (sumipan/nexus#8548)
- py311: align ruff target and drop Python 3.10 shims
- py314: raise supported Python floor to 3.14
- readme: set documented Python floor to >=3.14
- refactor!(interfaces): remove deprecated public API (#8550)
- **Breaking:** media: trim unused submodule __all__ exports (#8631)

### Removed

- persona: remove `mltgnt.persona.schema.validate_fm` and the unknown-key warnings from `validate_persona`; unknown keys are detected once in `parse_fm` and rejected by `load` (sumipan/nexus#8548)
- interfaces: remove `SlackClientProtocol` (`mltgnt.interfaces.slack`, deprecated in #4027); `adapt_client` / `PersonaScheduler(slack=...)` now raise `TypeError` for a client with only `post_message` instead of wrapping it with a `DeprecationWarning`; pass a `MediaClient` (sumipan/nexus#8550)
- routing: remove the `ChannelPersonaEntry` alias (aliased to `SpacePersonaEntry` in #3285); use `SpacePersonaEntry` (sumipan/nexus#8550)
- scheduler: remove `_hash_offset` from `mltgnt.scheduler` exports (private name, no deprecation period) (sumipan/nexus#8550)
- conversation: remove the test-only `mltgnt.conversation.fake_media` module (`FakeMediaEvent` / `to_turn_input`; no deprecation period) (sumipan/nexus#8550)
- media: trim `__all__` of `mltgnt.media` submodules to the names hosts use (definitions stay importable); remove `mltgnt.media._core.client` (use `mltgnt.interfaces.media`), `CancelOutcome` / `find_pending_uids` / `handle_cancel` from `mltgnt.media._core.cancel`, `OutboundMessage` from `mltgnt.media._core.types`, and the `KINDS` / `MESSAGE_KINDS` re-export from `mltgnt.media.webchat.store` (sumipan/nexus#8631)
- memory: trim `mltgnt.memory.__all__` to the names hosts use and drop the other re-exports (and the hidden `_SEMANTIC_API` re-exports); import them from their defining submodule instead (e.g. `read_memory_iterative` / `read_memory_with_sufficiency_check` from `mltgnt.memory.search`, `flush_memory_commits` from `mltgnt.memory._commit`, `forced_memory_tool` / `strip_trigger_words` from `mltgnt.memory.triggers`, `LlmCallError` from `mltgnt.memory.compaction`); `MEMORY_TOOL_SPECS` / `MemoryToolExecutor` / `SemanticStore` are now listed in `mltgnt.memory.__all__` (#8630)
- memory: drop `read_global` / `write_global` / `read_global_summary` / `DreamSelector` / `Synthesizer` from `mltgnt.memory.dream` (use `mltgnt.memory.dream.selector` / `mltgnt.memory.dream.synthesizer`), and narrow the `__all__` of `mltgnt.memory` submodules (#8630)
- memory: remove memory compaction from `mltgnt.memory.compaction` (`compact`, `needs_compaction`, `CompactionResult`, `PromoteCandidate`, `extract_promote_candidates`, `LlmCall` and helpers; `LlmCallError` stays), `SearchResult` from `mltgnt.memory._iterative`, `build_reflection_prompt` from `mltgnt.memory.reflection`, and `read_dream_summary` / `write_global` / `read_global_summary` from `mltgnt.memory.dream.api` (#8630)
- conversation: trim `mltgnt.conversation.__all__` to `configure` and the submodules; remove `get_config` and the `Attachment` / `HistoryMessage` / `TurnInput` / `TurnResult` / `ConversationConfig` re-exports (import them from `mltgnt.conversation.types` / `mltgnt.interfaces.turn` / `mltgnt.config`); remove `TurnHandler` from `mltgnt.conversation.types` (use `mltgnt.interfaces.turn`); remove `record_session` from `mltgnt.conversation.session_store` and `drain_to_turn_input` / `drained_entries_meta` / `record_job` / `record_job_by_key` / `set_config_provider` / `set_lock_registry` from `mltgnt.conversation.thread_queue`; narrow the `__all__` of `session_compact` / `session_store` / `thread_index` / `thread_queue` (sumipan/nexus#8632)
- interfaces: drop the `ChatInput` / `ChatOutput` / `Attachment` / `HistoryMessage` / `TurnHandler` / `TurnInput` / `TurnResult` / `HubAddress` / `HubMessage` / `HubTransport` re-exports from `mltgnt.interfaces`; import them from `mltgnt.interfaces.types` / `mltgnt.interfaces.turn` / `mltgnt.interfaces.hub` (sumipan/nexus#8632)
- routing: remove `RoutingRule` / `evaluate` from `mltgnt.routing` and `extract_json_object` from `mltgnt.routing.triage`; drop the `TRIAGE_PROFILE_MAX_CHARS` / `extract_triage_section` / `prepare_profile_for_triage` / `detect_nickname` / `find_observers_in_space` / `resolve_persona` re-exports from `mltgnt.routing` (import them from `mltgnt.routing.triage` / `mltgnt.routing.channel_router`); remove `DiscoverRound` from `mltgnt.routing.agentic_discover.__all__` (sumipan/nexus#8632)
- core: trim `mltgnt.__all__` to `[]` and drop every top-level re-export (`Persona` / `load_persona` / `run_persona_prompt` / `list_personas` / `validate_persona`, `AgentResult` / `AgentRunner`, `enqueue_dag` / `enqueue_and_wait`, `PersonaScheduler` / `ScheduleJob`, `ChatInput` / `ChatOutput` / `Message` / `PersonaProtocol`, `read_memory_by_relevance` / `read_memory_iterative` / `read_memory_with_sufficiency_check`, `DreamSection` / `DreamSummary` / `read_dream` / `write_dream`); `__version__` stays defined but is no longer in `__all__`; import from the defining package instead (e.g. `mltgnt.persona`, `mltgnt.agent`, `mltgnt.scheduler`) (sumipan/nexus#8633)
- agent: drop `DefaultReflexionEvaluator` / `FINISH_TOOL` / `Plan` / `PlanItem` / `REFLEXION_EXHAUSTED_TOOL` / `RepeatGuard` / `TrackingCaller` / `WorkLoopOutcome` / `make_skill_tool` and the `DirectAgentResult` / `DispatchDecision` / `MODE_DELEGATE` / `MODE_REPLY` / `make_dispatch_decision` / `MemoryWorkerResult` / `PreflightContext` / `SkillWorkerResult` / `run_preflight` / `extract_artifact_references` / `has_work_request` / `is_create_request` / `match_deferred_promise` / `should_force_delegate` / `should_preempt_delegate` re-exports from `mltgnt.agent` (import them from `mltgnt.agent.dispatch_decision` / `mltgnt.agent.dispatch_preflight` / `mltgnt.agent.deterministic_gate`) (sumipan/nexus#8633)
- bridges: trim `mltgnt.bridges` to `ghdag_bridge`; drop the `DagStep` / `enqueue_dag` / `enqueue_and_wait` / `md_read` / `md_write` / `call_llm` re-exports (import them from `mltgnt.bridges.ghdag_bridge` / `mltgnt.bridges.files_adapter` / `mltgnt.bridges.llm_adapter`) and remove `mltgnt.bridges.hooks_adapter` (`MltgntHooks` / `create_audit_writer`) (sumipan/nexus#8633)
- skill: drop `match` / `build_extra_context` / `SkillFile` / `SkillRegistry` / `ArtifactSpec` / `ProducesSpec` / `ConsumesSpec` / `SkillRunResult` / `SkillMatchResult` / `lint_skill_meta` from `mltgnt.skill` and `discover_bodies` from `mltgnt.skill.__all__`; remove `mltgnt.skill._registry` (`SkillRegistry`) (sumipan/nexus#8633)
- persona: drop `PersonaContext` / `format_persona_body` re-exports from `mltgnt.persona` (import them from `mltgnt.persona.types` / `mltgnt.persona.formatter`); remove `mltgnt.persona.list_personas` (wrapper; `mltgnt.persona.registry.list_personas` stays) / `validate_persona`, `mltgnt.persona.compress` (`compress_heavy_to_light` / `regenerate_light_block`) and `mltgnt.persona.result_format` (`format_result_for_persona`) (sumipan/nexus#8633)
- scheduler: drop `SchedulePaths` / `load_schedule_jobs` from `mltgnt.scheduler`; `run_dream_action` is no longer in `mltgnt.scheduler.actions.dream.__all__` (sumipan/nexus#8633)
- daemon: drop `PidLock` from `mltgnt.daemon` and remove `mltgnt.daemon._skill_watcher` (`SkillWatcherComponent`) (sumipan/nexus#8633)
- config: drop the `EN` import from `mltgnt.config` and `DEFAULT_WEIGHT_MAP` from `mltgnt.config.__all__`; `EN` is no longer in `mltgnt.config.language.__all__` (sumipan/nexus#8633)

### Added

- **Breaking:** persona: reject unknown frontmatter keys at load time
- memory: trim unused mltgnt.memory public exports
- conversation: trim unused public exports in conversation, interfaces, routing
- api: trim core package public exports (#8633)
- scheduler: allow persona-free scheduled LLM skill jobs

### Fixed

- py311: drop stale imports and unblock convention tests
- engine: resolve claude fallbacks via system_default_engine (#8544)
- memory: remove private names from mltgnt.memory __all__
- CP2 review - add changelog entry (#8548)
- CP2 review - add changelog entry (#8550)
- CP2 review - add changelog entry (#8631)
- CP2 review - add changelog entry (#8630)
- CP2 review - add changelog entry (#8632)
- CP2 review - add changelog entry, keep ExitStatus import in mltgnt.skill (#8633)
- CP2 review - keep context persona name, parametrize AC tests, add changelog (sumipan/nexus#8728)
- repair: persona-free LLM skill test in execute_skill_action (#8728)

## v0.149.0

### Added

- scheduler: turn action (`PersonaScheduler(turn_handler=...)` registers `turn` to run one persona turn per job) (#8628)
- skill: run top-level frontmatter as scheduled shell jobs
- scheduler: add turn action for scheduled persona turns
- scheduler: run skill declarations after scheduled LLM jobs

### Removed

- conversation: drop `PersonaTurnConfig` / `PersonaTurnHandler` from `mltgnt.conversation` exports; import them from `mltgnt.agent.persona_turn` (#8540)
- media: remove the private `mltgnt.media._core.id_map` path; use the public `mltgnt.media.id_map` (now backed by `mltgnt.interfaces.id_map`) (#8540)
- persona: remove `mltgnt.persona.memory`; its dedupe and tool trace helpers move to `mltgnt.memory.turn_records` (#8540)

### Changed

- layers: move cross-layer helpers for lint-imports (#8540)

### Fixed

- CP2 review - record module moves in CHANGELOG (#8540)
- CP2 review - restore fixture trailing newlines and docstring spacing (#8629)
- CP2 review - add changelog entry and bound test wait (#8628)

## v0.148.1

### Changed

- checks: declare version.policy none for mltgnt PRs

## v0.148.0

### Added

- hub: allow per-room memory store and guard bypass

### Fixed

- repair: annotate hub room store as JsonlMessageStore for mypy (#8587)

## v0.147.7

### Changed

- readme: align with v0.147.6 API and pyproject bounds

## v0.147.6

### Added

- conventions: strip downstream vocabulary from src (#8545)

## v0.147.5

### Added

- errors: add MltgntError code/hint contract and unify CLI stderr (#8543)

## v0.147.3

### Fixed

- types: clear mypy errors and extend dev lint gate

## v0.147.2

### Changed

- ghdag: import Permission and reply block from public ghdag APIs

## v0.147.1

### Added

- docs: add llms.txt agent overview and convention tests

## v0.147.0

### Added

- skill: add SKILL.md declaration split, check, and run

## v0.146.1

### Fixed

- persona: warn once per persona for unknown weight_map sections

## v0.146.0

### Added

- **Breaking:** skill: LLM matching runs only when engine is passed

## v0.145.0

### Added

- slack: return SaveImagesResult with skipped reasons from save_images

## v0.144.6

### Added

- slack: fetch thumbnails when Slack images exceed max_bytes

## v0.144.5

### Added

- scheduler: add notify_silent to suppress web push on scheduled posts

### Fixed

- repair: align LLM mock with LLMResult.ok in test_runner (#8287)

## v0.144.4

### Added

- checks: run branch-affected tests in the dev pipeline

## v0.144.3

### Changed

- issuesmith: add checks declaration for mltgnt

## v0.144.2

### Added

- webchat: add cross-channel activity feed

## v0.144.1

### Fixed

- webchat: show push controls on narrow viewports

## v0.144.0

### Fixed

- bridges: localize rejected result detection in mltgnt
- repair: use the public reply-block parser without deep ghdag imports (#7917)

## v0.143.0

### Fixed

- bridges: restore legacy PIPELINE_STATUS parsing for DAG hooks

## v0.142.11

### Changed

- tests: stop pinning README content in convention tests

## v0.142.10

### Changed

- readme: install ghdag from git tag before mltgnt

## v0.142.9

### Changed

- deps: declare ghdag as a lower bound only

## v0.142.8

### Changed

- bump ghdag to v0.152.2

## v0.142.7

### Changed

- bump ghdag to v0.152.1

## v0.142.6

### Changed

- bump ghdag to v0.152.0

## v0.142.4

### Changed

- bump ghdag to v0.151.1

## v0.142.3

### Changed

- bump ghdag to v0.151.0

## v0.142.2

### Changed

- bump ghdag to v0.150.2

## v0.142.1

### Changed

- bump ghdag to v0.150.1

## v0.142.0

### Added

- scheduler: delegate fan-out to ghdag reply blocks (#7554)

### Fixed

- repair: route reply-block fan-out parsing through ghdag_bridge (#7554)

## v0.141.12

### Changed

- bump ghdag to v0.150.0

## v0.141.11

### Changed

- bump ghdag to v0.149.0

## v0.141.10

### Changed

- bump ghdag to v0.148.0

## v0.141.9

### Changed

- bump ghdag to v0.147.4

## v0.141.8

### Changed

- bump ghdag to v0.147.3

## v0.141.7

### Changed

- bump ghdag to v0.147.2

## v0.141.6

### Changed

- bump ghdag to v0.147.1

## v0.141.5

### Changed

- bump ghdag to v0.147.0

## v0.141.4

### Changed

- bump ghdag to v0.146.3

## v0.141.3

### Changed

- bump ghdag to v0.146.2

## v0.141.2

### Changed

- bump ghdag to v0.146.1

## v0.140.1

- **Memory context**: optional `recent_peer` / `recent_per_thread_entries` on `build_memory_context` (and `peer` / `per_thread_entries` on `recent_episodes_text`) to narrow cross-thread episodic excerpts by conversational counterparty and per-thread caps before the global tail limit.

## v0.140.0

- **Turn and episodic memory**: optional `TurnInput.author_id` from media events or the drained inbox; optional `MemoryEntry.peer` on `append_memory_entry` / `append_turn_episodes`; `thread_queue.drained_author` for a single inbox author.

## v0.139.3

- **WebChat mobile channels**: on narrow screens, switch between a full-width channel list and the conversation; header back button opens the list via `#channels` history. Unread channels use bold text instead of dots (back button shows a dot when any channel is unread).

## v0.139.1

- **BREAKING**: WebChat message APIs move to `GET /api/channels` and `GET|POST /api/c/{slug}/...` (messages, threads, bookmarks, stream). Channel-less `/messages` paths are removed.
- **BREAKING**: `GET /config` returns `channels` and `default_channel` instead of `channel_name` / `channel_slug`.
- **BREAKING**: `PushWorker` takes `channels: Sequence[tuple[str, WebChatStore]]` instead of `(store, *, channel_slug=...)`.
- **BREAKING**: PWA manifest `start_url` is `/` (default channel redirect). Reload open tabs after upgrade so the UI uses the new API paths.

## v0.139.0

- **WebChat multi-channel config**: add `WebChatChannel`, `ResolvedWebChatChannel`, and `WebChatMediaConfig.channels` for extra channels (`space_id` `<base>.<slug>`, default store under `<store_dir>/../channels/<slug>`). `WebChatClient` routes `post` / `upload` by `space` and adds `store_for(space)`.
- **BREAKING**: `WebChatClient.post` / `upload` no longer write to the default channel when `space` is unknown; they return `None` / `False` and log a warning instead.

## v0.138.80

- Follow ghdag v0.142 `TaskQueue` in `enqueue_and_wait` / `enqueue_dag` (fixes ImportError on ghdag v0.142+).

## v0.138.49

- **BREAKING** Dispatch preflight: removed `PreflightContext.secretary_memo` and `run_preflight(read_secretary_memo_fn=...)`. `memory_tail` is now the memory excerpt as-is; include extra notes in the context you pass (for example the memory worker excerpt).

## v0.138.45

- **ghdag v0.134.5**: `call_llm` forwards `route=[(engine, model or None)]` to `ghdag.llm.call`, fixing `TypeError` from removed `engine`/`model` kwargs after the ghdag pin bump.

## v0.138.41

- **Dispatch preflight**: `PreflightContext.secretary_memo` and `run_preflight(read_secretary_memo_fn=...)` are optional; removal is planned for the next minor release.

## v0.138.40

- **PersonaScheduler**: remove default state directory and schedule file paths; pass `state_dir` and a schedule source (`yaml_path`, `SchedulerConfig.schedule_yaml`, or `jobs`) or construction raises `ConfigError`.

## v0.138.38

- **Positioning**: align package description and README with persona agents that live in chat; document media as part of the library (no runtime behavior changes).

## v0.138.27

- **ghdag v0.132.0**: `mltgnt.bridges.llm_adapter.call_llm` wraps the single `ghdag.llm.call` and returns `LLMResult` (`call_text` / `TextResult` were removed upstream). Callers and `format_result_for_persona` read success from `.ok` instead of `.success`.

## v0.138.7

- **ghdag imports**: use one-segment package paths only (`ghdag.pipeline`, `ghdag.dag`, etc.); deep paths and shims are forbidden, enforced by `tests/conventions/test_ghdag_import_depth.py`.

## v0.138.0

- **Reflection job (deterministic)**: add `mltgnt.memory.reflect_job` with `build_collect_payload`, `validate_llm_payload`, `apply_from_payloads`, and reflect-state helpers for host-run reflection DAGs (Issue #6239).

## v0.137.0

- **Memory host wiring**: add `build_memory_context`, `thread_tail_text`, `recent_episodes_text`, `append_turn_episodes`, `forced_memory_tool`, `strip_trigger_words`, `build_memory_gate`, and `MigrationGuardedMemoryToolExecutor` under `mltgnt.memory`; `LanguagePack` gains three memory section headings.

## v0.136.4

- **Testing policy**: add T13 wall-clock ratchet (`tests/conventions/test_no_wallclock_in_tests.py` plus `known_wallclock_tests.txt`) and a suite-wide pytest timeout of 300 seconds via `pytest-timeout`.

## v0.136.3

- **WebChat layout**: header usage meters no longer overflow the fixed-height header (groups sit side by side, and move to their own row on narrow screens); each day's messages live in their own section so sticky day pills no longer pile up on top of each other.

## v0.136.0

- **Matrix medium**: optional `mltgnt.media.matrix` package (stdlib only): `MatrixMediaConfig`, `MatrixClient` (`MediaClient` over Client-Server API), `MatrixSubscriber` (`/sync` long-poll), `to_media_event`, and `to_html` for formatted messages. Unencrypted rooms only; homeserver URL, bot user, room map, and `MATRIX_ACCESS_TOKEN` (configurable env name) are required at host wiring time.

## v0.135.2

- **Hub guard**: `too_fast` applies only within an existing thread; root posts no longer inherit the room-wide message interval check (Issue #6030).
- **Hub client**: `HubClient.last_error` and `UrllibTransport.last_error` report structured failure reasons, including `http:<status>:<reason>` from API rejections, without changing transport return types.

## v0.135.0

- **WebChat header meters**: optional `header_meters_url` on `WebChatMediaConfig` (same-origin path only). The browser fetches host-provided usage JSON and renders header usage/progress bars; failures hide the region without affecting chat.

## v0.134.9

- **Testing policy**: split oversized test modules (T8) into focused files without changing test names (Issue #5968).

## v0.134.8

- **Testing policy**: remove T1-T5 anti-pattern tests and consolidate behavior-focused coverage (Issue #5963).

## v0.134.7

- **WebChat row display**: `WebChatClient.post(extra={"author", "display"})` can override the row author and attach a hub-validated `display` (`name` / `icon_url`); `WebChatStore.append(extra=)` forwards extra fields to JSONL rows; the UI prefers row `display` for message avatars and names via `rowName` / `rowAvatar`.

## v0.134.5

- **Testing policy**: add TESTING.md with what tests protect, ten rules (T1-T9 and T12), and how to remove tests.

## v0.134.0

- **WebChat PWA and Web Push**: installable manifest (`/manifest.webmanifest`), service worker (`/sw.js`), and default icons; optional `webchat-push` extra with VAPID-backed subscription APIs and a tail worker that sends a fixed-body agent-reply notification (no message text in the payload) for agent replies only. `GET /config` exposes `push_enabled`; the UI registers push from a header control when supported (iOS requires Add to Home Screen).

## v0.133.0

- **Thread queue attachments**: messages queued while a conversation is running now persist `Attachment` metadata in the inbox JSON, restore them on drain (`drained_attachments`, `TurnInput.attachments`), and mark composite lines with `[attachments: n]`. `MediaBridge` forwards event attachments through `thread_reactions.admit` and into finalized turns. Default `composite_header` no longer implies work is still in progress.

## v0.132.0

- **WebChat channel URLs**: `GET /` redirects to `/c/<channel_slug>`; thread, permalink, and bookmarks views use `/c/<slug>/t/<id>`, `/p/<id>`, and `/bookmarks`. `WebChatMediaConfig.channel_slug` (default `"general"`) is exposed in `GET /config`; the UI syncs panel state with `history.pushState` / `popstate` and adds Copy link on messages.

## v0.131.1

- **Hub guard**: the agent-run limit (`max_agent_run`) now applies only to replies in an existing thread. A root post starts a new thread, but the server checked it against every message in the room that day, so after a few persona exchanges anywhere in the room a new request was rejected with `409 agent_run_exceeded` (the client, which checks a root post against an empty context, let it through).

## v0.131.0

- **Hub sender display**: `HubMessage.display` (`mltgnt.interfaces.hub.HubDisplay`, optional `name` and `icon_url`) lets a sender say how it wants to be shown, so any host can render the same name and icon (for example in a Slack mirror). `HubClient(..., display=HubDisplay(...))` attaches it to every post; `POST /rooms/{room}/messages` accepts and stores `display`, and rows without it read as before. `icon_url` must be `http(s)://`; the value is self-declared and is not used for routing or auth.

## v0.130.0

- **Hub message contract**: `HubMessage` / `HubAddress` in `mltgnt.interfaces.hub` with JSONL row mapping and a `HubTransport` protocol for send, poll, revise, and guard context.
- **JsonlMessageStore**: shared append / revise / read helpers in `mltgnt.media._core.jsonl_store` for per-room hub logs.
- **`mltgnt hub serve`**: YAML-driven FastAPI hub (`mltgnt.media.hub.server`) with bearer auth, guard checks, and room polling.
- **`HubClient`**: `MediaClient` over the hub HTTP API with outbound guard pre-checks and optional `outbound_filter` (`mltgnt.media.hub.client`).
- **`HubSubscriber`**: `DaemonComponent` that polls configured rooms, persists cursors, and delivers inbound `MediaEvent`s (`mltgnt.media.hub.subscriber`).

## v0.128.0

- **WebChat looks like a Slack channel**: dark theme, channel header and tabs (`channel_name`, default `"general"`), message grouping and day dividers, hover actions (reply in thread / save), Slack-style thread summary and a thread pane that goes full screen on narrow screens. The page loads the latest 100 root messages across days and pages older ones in when scrolled to the top, Slack-style, ending with a channel intro (`GET /messages?limit=&before=<ts>`); a reload no longer drops earlier days. Enter no longer sends while an IME is composing.
- **WebChat image attachments**: `POST /files?name=` stores a PNG / JPEG / GIF / WebP body (`max_upload_bytes`, default 20 MiB) under `files_dir` (default `<store_dir>/../files`) and returns `{id, name, content_type, size}`; `GET /files/{day}/{name}` serves it. `POST /messages` accepts `files: [{"id", "name"}]` (text may then be empty); the row keeps `files` across status / update revisions and the `MediaEvent` carries them as `attachments` with the local path in `uri`. `WebChatClient.upload` now posts an image instead of returning `False`.
- **WebChat avatars by URL**: an `avatars` value may be an `http(s)://` URL instead of a file under `assets_dir`.
- `WebChatStore.enrich_many` / `recent`; `read` / `read_all` / `thread` read the day files once per call instead of once per row.

## v0.127.0

- **BREAKING:** Remove the deprecated aliases and wrappers that #4024 / #3285 kept for one release (#5045). Use the replacement on the right:
  - `mltgnt.conversation.thread_queue`: `_thread_queue_config` → `thread_queue_config`, `_read_state` → `read_state`, `_is_stale` → `is_stale`
  - `mltgnt.conversation.thread_index`: `_write_post_content` → `write_post_content` (or `set_post_content_writer()`)
  - `mltgnt.conversation.session_compact`: `_estimate_tokens` → `estimate_tokens`, `_format_turns_for_prompt` → `format_turns_for_prompt`, `_build_prompt` → `build_prompt`, `_audit_path` → `audit_path`
  - `mltgnt.conversation.session_store`: `_sessions_dir` → `sessions_dir`
  - `mltgnt.conversation.thread_persona_store`: `_LOCK` → `LOCK`, `_ttl_days` → `ttl_days`, `_is_expired` → `is_expired`, `_compact` → `compact`
  - `mltgnt.skill.loader`: `_build_meta` → `build_meta`
  - `mltgnt.routing` / `mltgnt.routing.channel_router`: `resolve_responding_persona(channel, text, thread_ts, channel_map, thread_persona_map)` → `resolve_persona(text, space_id=channel, conversation_id=f"{channel}:{thread_ts}" if thread_ts else None, persona_map=channel_map, pinned_personas=thread_persona_map)`, `find_observers` → `find_observers_in_space`

  `thread_queue.admit()` and `thread_index.register_bot_post()` now look up `thread_queue_config` / `write_post_content` at call time, so patch those public names (or use `set_config_provider()` / `set_post_content_writer()`). `ChannelPersonaEntry` stays as an alias of `SpacePersonaEntry`.

## v0.126.0

- **Added `mltgnt.config.SkillConfig`** (#5060): frozen dataclass with `passthrough_env: tuple[str, ...] = ()` plus process-wide `get_skill_config()` / `set_skill_config()` (importable from `mltgnt.config`, not in `__all__`). A `str` value raises `TypeError`; other iterables are normalized to a tuple.
- **BREAKING:** `mltgnt.skill.runner.run` no longer substitutes `$NIKKI_ROOT` implicitly. Only the names declared in `SkillConfig.passthrough_env` are replaced with their environment value (empty when unset); undeclared `$KEY` stay as is. Built-in keys (`$ARGUMENTS` / `$PERSONA` / `$SKILL_DIR` / `$REPO_ROOT` / positional) are unchanged and take precedence. Hosts that relied on the old behavior must declare the names at each process entry point before bumping, e.g.:

  ```python
  try:
      from mltgnt.config import SkillConfig, set_skill_config
  except ImportError:
      pass
  else:
      set_skill_config(SkillConfig(passthrough_env=("NOTES_ROOT", "NIKKI_ROOT")))
  ```

## v0.125.3

- **Public API exports** (#5037): `mltgnt.media.__all__` re-exports 27 names from `mltgnt.media._core.*` (without importing `media.slack` / `media.webchat`); `mltgnt.agent` exports `LLMCaller`, `RetryConfig`, `ToolExecutor` and `REFLEXION_EXHAUSTED_TOOL`; `bridges.hooks_adapter` imports `check_pipeline_status` and `default_check_rejected` from public `ghdag.dag`. (`eb16d03`)

## v0.125.2

- Rewrite the README for v0.125.1. (`14ff1ef`)

## v0.125.1

- Bump ghdag to v0.101.2. (`7331104`)

## v0.125.0

- **Localized legacy persona headings and Phase 1 meta lines come from the language pack** (#5040): `LanguagePack` gains `persona_section_aliases`, `phase1_meta_prefixes` and `phase1_meta_markers` (all empty in `EN`); `persona.extractor.extract`, `routing.triage.extract_triage_section` and `memory.compaction._sanitize_phase1_output` take a `pack` keyword argument. **BREAKING:** `mltgnt.config.PERSONA_SECTION_ALIASES` is removed; consumers read `get_language_pack().persona_section_aliases` at run time. (`d9528c4`)
- Use an ASCII dummy language pack for legacy persona heading tests. (`793c714`)

## v0.124.1

- **Scheduler robustness** (#5034): an exception raised by a job action is logged with a traceback, marks the job failed (`"<ExceptionType>: <message>"`) and posts a `Job raised` notification instead of killing the job thread silently. `ghdag_bridge.enqueue_and_wait` / `enqueue_dag` request a cancel of a timed-out task via the `jobs/cancel/<uuid>` marker. New `SchedulePaths.prune(today, keep_days=30)`, called once per day by `PersonaScheduler` (`state_keep_days=30`). A dropped `chain_every_run` run now logs a warning, and `stop()` no longer waits for the rest of the loop sleep. (`2bb3747`)

## v0.124.0

- **`mltgnt.agent.work_loop`** (#5002): `run_work_loop` wraps `AgentRunner` with planning, `RepeatGuard`, optional `run_skill` via `SkillRunner` / `GhdagSkillRunner` (`enqueue_and_wait` with `parent_correlation_id`), and `events_sink` callbacks (`work_loop_step` / `work_loop_plan_failed`). Exports include `WorkLoopConfig`, `WorkLoopOutcome`, `WorkLoopDeadline`, `FINISH_TOOL`, `TrackingCaller`, `is_plan_prompt`, `make_skill_tool` and `run_skill_contract`. (`55335ec`)
- CP2 review fixes for `work_loop`. (`ebc399f`)

## v0.123.10

- Bump ghdag to v0.101.1. (`a315ada`)

## v0.123.9

- Bump ghdag to v0.101.0. (`72b6e5a`)

## v0.123.8

- Bump ghdag to v0.100.8. (`9fbe543`)

## v0.123.7

- Bump ghdag to v0.100.7. (`125d810`)
- Bump ghdag to v0.100.7. (`9ea8b3b`)

## v0.123.6

- Bump ghdag to v0.100.5. (`bb79ca6`)

## v0.123.5

- Bump ghdag to v0.100.4. (`fc34b7f`)

## v0.123.4

- Bump ghdag to v0.100.3. (`9c1d4aa`)

## v0.123.3

- Bump ghdag to v0.100.2. (`af80f04`)

## v0.123.2

- Bump ghdag to v0.100.1. (`7fe5b91`)

## v0.123.1

- Rewrite the README for v0.123.0 (#4499). (`7c5475b`)

## v0.123.0

- Forward `action_args.task_timeout_sec` from the scheduler as the ghdag task timeout (#4539). (`d524caf`)

## v0.122.0

- Document the `JA` removal, the `EN` default and the `set_language_pack` migration (#4493). Host migration (keep this order): (1) define your own `LanguagePack` and replace every `JA` import with it; (2) at daemon startup, call `set_language_pack(your_pack)` once, before any `MediaConfig` is built; (3) only then raise the mltgnt version pin. (`4395a6f`)

## v0.121.0

- Bump ghdag to v0.100.0. (`007c9b5`)

## v0.120.0

- **BREAKING: `mltgnt.config.language.JA` is removed** (#4487). No compatibility alias is kept, so `from mltgnt.config.language import JA` raises `ImportError`; defaults now come from the current pack (`EN` unless replaced). The CJK exception for `src/mltgnt/config/language.py` is gone: all of `src/` is covered by the same zero-CJK check as `tests/`. (`480e73a`)

## v0.119.0

- Switch persona directory layout tests in memory from the `JA` to the `EN` pack (#4492). (`89f2191`)

## v0.118.0

- Switch `media/_core` tests from the `JA` to the `EN` language pack (#4491). (`5f5f188`)

## v0.117.0

- Switch media core types tests from the `JA` to the `EN` pack (#4490). (`9f29435`)

## v0.116.0

- Pin the call-time `thread_queue` language pack lookup in tests (#4489). (`a616d65`)

## v0.115.0

- Pin agent URL extraction around full-width parentheses and periods in tests (#4488). (`15396cc`)

## v0.114.0

- Translate the scheduler `enable_pipeline` docstring to ASCII English (#4486). (`53c5a3b`)

## v0.113.0

- `memory.dream.synthesizer` reads its default `exclude_stems` from the current language pack (#4484). (`0b58dfb`)

## v0.112.0

- `thread_queue` cancel words and composite message text are read from the current language pack at call time, not fixed at import time (#4480). (`860a9bd`)
- Replace CJK punctuation in the skill runner docstring with ASCII (#4482). (`722b3d8`)

## v0.111.0

- Resolve the `deterministic_gate` language pack at call time and drop CJK literals (#4479). (`fea9faa`)
- Build CJK punctuation via `chr()` and update the default-pack test for call-time resolution (#4479). (`af8939f`)

## v0.110.0

- Persona code resolves the default language pack at call time instead of `JA`, including the excluded persona stems in `persona.registry` (#4477). (`5cffa39`)
- Follow the `EN` default exclude stem in persona tests and cover call-time pack resolution (#4477). (`bf881ce`)

## v0.109.0

- Media defaults resolve the current language pack at call time instead of `JA`: `MediaConfig.language` defaults to the current pack at construction time. (`028202e`)
- Align the `MediaConfig` default language test with the current pack (#4475). (`3883c06`)

## v0.108.0

- Bump ghdag to v0.99.0. (`a74d1fc`)

## v0.107.0

- **English pack and current-pack API**: new `EN`, `get_language_pack()` and `set_language_pack(pack)` in `mltgnt.config.language`, also re-exported from `mltgnt.config`. `set_language_pack` raises `TypeError` when `pack` is not a `LanguagePack`. (`a385282`)

## v0.106.0

- Bump ghdag to v0.98.0. (`b67e646`)

## v0.105.0

- Bump ghdag to v0.97.0. (`429767e`)

## v0.104.0

- Bump ghdag to v0.96.0. (`d04c767`)

## v0.103.0

- Bump ghdag to v0.95.0. (`391a5ca`)

## v0.102.0

- Bump ghdag to v0.94.0. (`33d80e5`)

## v0.101.0

- Bump ghdag to v0.93.0. (`5b384f0`)

## v0.100.0

- Bump ghdag to v0.91.0. (`bf9ccce`)
- Bump ghdag to v0.92.0. (`7f78cb0`)

## v0.99.0

- Bump ghdag to v0.91.0. (`4d77240`)

## v0.98.0

- Bump ghdag to v0.89.0. (`50a14c8`)

## v0.97.0

- Rewrite the README for v0.96.0. (`bbca0c8`)

## v0.96.0

- Update README version references to v0.95.0. (`2164002`)

## v0.95.0

- Update README version references to v0.94.0. (`6263051`)

## v0.94.0

- Rewrite the README for v0.93.0. (`6e25978`)

## v0.93.0

- Bump ghdag to v0.88.0. (`8d28b0c`)

## v0.92.0

- Align README version references with v0.91.0. (`1e90269`)

## v0.91.0

- Rewrite the README for the v0.90.0 public API and media layer. (`a140541`)

## v0.90.0

- Bump ghdag to v0.87.0. (`505df1e`)

## v0.89.0

- Align README version references with the v0.88.0 release. (`477ac94`)
- Add `TurnResult.post_options` and pass it through the media bridge. (`115dfed`)

## v0.88.0

- Align the WebChat UI with Slack and enrich the SSE stream. (`749b667`)

## v0.87.0

- Extend `SlackClient` with extra kwargs, upload and unreact. (`f445a4d`)

## v0.86.0

- Rewrite the README for v0.85.0. (`0842091`)
- Add the WebChat 2-pane UI, bookmarks and the cross-media reaction contract. (`fe858a7`)
- Align the `TurnResult` field test with reactions (#4211). (`a159cda`)
- CP2 review fixes: WebChat reply counts use the latest snapshot per message, Markdown links only allow safe URL schemes, and the bookmark panel updates live. (`2b3af11`)

## v0.85.0

- Rewrite the README for v0.84.0. (`cbc2687`)

## v0.84.0

- Bump ghdag to v0.86.0. (`51a3e09`)

## v0.83.0

- Rewrite the README for v0.82.0. (`2d0ac25`)

## v0.82.0

- Bump ghdag to v0.85.0. (`f75b65b`)

## v0.81.0

- Bump ghdag to v0.84.0. (`283dae0`)

## v0.80.0

- Add the WebChat medium and cross-media contract tests (#4032). (`c7e70df`)

## v0.79.0

- **Media turn bridge and host hooks** (#4031): new `mltgnt.media._core.hooks.HookRegistry` with `on_inbound` / `before_dispatch` / `after_post` / `on_result` hooks (run in registration order; a raising hook is logged and skipped) and `mltgnt.media._core.bridge.MediaBridge(client, handler, config, hooks)`. `handle_event(event)` admits the event through `thread_reactions`, builds a `TurnInput` with `session_store` history, calls `TurnHandler.handle` and posts the reply to the same thread; a delegated task result is kept as a pending record until `deliver_result(uid, body)` posts it and fires `on_result`. (`30a60d0`)

## v0.78.0

- Add progress, watchers, component, guards and the plan gate to `media._core` (#4030). (`e724a6f`)

## v0.77.0

- Add the semantic memory store, core renderer, memory tools, reflection and archive (#4037). (`8ba4b85`)

## v0.76.0

- Add `media._core` helpers and the Slack media implementation (#4029). (`198bac0`)

## v0.75.0

- **Media layer contract** (#4027): new `mltgnt.interfaces.media` with `Status` (`str` Enum: `RECEIVED` / `WORKING` / `DONE` / `FAILED` / `CANCELLED`), the `MediaClient` Protocol (`post` / `update` / `set_status` / `upload`) and `adapt_client(obj)`, plus the `mltgnt.media` package skeleton (`media._core.types`, `media._core.client`, `media._core.config.MediaConfig`), the `mltgnt[slack]` / `mltgnt[webchat]` extras and `.importlinter` layering for `media`. `PersonaScheduler(slack=...)` accepts a `MediaClient`. `SlackClientProtocol` (`post_message`) is deprecated: `adapt_client` wraps such a client and emits one `DeprecationWarning`; removal is planned for the next minor (Y) bump. (`af69590`)
- Use ASCII defaults for the `LanguagePack` media vocabulary (`approval_words`, `status_labels`, `enqueue_failed_text`, `progress_line_pattern`) (#4027). (`e9b739c`)
- Describe the `LanguagePack` media vocabulary defaults accurately in the changelog (#4027). (`a6abf56`)

## v0.74.0

- Expose public names and injection points for host-used private conversation helpers (#4024). (`9aa2519`)

## v0.73.0

- Rewrite the README for v0.72.0. (`dae389b`)

## v0.72.0

- Bump ghdag to v0.83.0. (`aea3fb4`)

## v0.71.0

- **Debounced git commits of memory files** (nexus #3833): `mltgnt.bridges.files_adapter.commit(paths, message, *, sink="memory", trailers=None)` passes through to the ghdag `ghdag.vcs` sink. `append_memory_entry`, `compact` (final write only), `write_dream` and `write_global` schedule a per-path debounced commit after a successful write; new `MemoryConfig.commit_debounce_sec` (default `300.0`, `<= 0` commits synchronously) and `mltgnt.memory.flush_memory_commits()` (also registered with `atexit`). Commit failures are logged and never affect the write, and nothing is committed unless `ENABLE_GIT` is truthy. (`3470731`)
- Pin ghdag v0.82.0 (the first release with `ghdag.vcs`). (`0791364`)

## v0.70.0

- **Agent work mode** (#3855): `AgentRunner` gains keyword arguments that all default to the previous behavior: `history_mode="full_trace"` (numbered tool trace plus `[REFLEXION] <feedback>` lines, old results folded past `history_max_chars`), `plan` (`mltgnt.agent.plan.Plan`, updated from `plan_update` and returned as `AgentResult.plan`), `max_reflexions` (stops with `REFLEXION_EXHAUSTED_TOOL`) and `step_hook(entry)`. New exports: `Plan`, `PlanItem`, `parse_plan`, `build_plan_prompt` and `DefaultReflexionEvaluator`. (`d1750a4`)

## v0.69.0

- Bump ghdag to v0.81.0. (`5cba7d0`)
- **`MemoryConfig.dream_engine`**: selects the LLM engine (`"claude"` / `"cursor"` / `"codex"`, default `"claude"`; empty means `"claude"`) used by the `memory_dream` schedule action, so cursor- or codex-only hosts no longer fail the daily dream job. `MemoryConfig.dream_model` now defaults to `""`: `claude` then falls back to `claude-haiku-4-5-20251001` (unchanged), other engines use their ghdag default, and an explicit value is passed through. (`e6636c8`)

## v0.68.0

- **Selectable engine for skill matcher LLM stages** (#3806): `match` / `match_pipeline` accept a keyword-only `engine` (default `"claude"`) used by both the agentic discover stage and the LLM intent-classification stage. `_DEFAULT_MATCHER_MODEL` applies only to claude; other engines get `model=None` unless `model` is given. `resolve_skill` gains `matcher_engine`, and the scheduler `enable_pipeline` path passes the job / persona engine to `match_pipeline`. (`ef5fe37`)
- Keep added comments and docs ASCII (no CJK in the public repository). (`093dea0`)
- CP2 review fixes: drop a duplicate CHANGELOG entry with full-width parentheses and use an ASCII arrow in a test docstring. (`5a33c17`)

## v0.67.1

- `tests/scheduler/test_chain_every_run.py::test_dependent_fires_again_on_next_upstream_run` no longer races the runner thread: it waits until no job is in `_running` before the second `tick` (#352). No runtime change. (`60e667a`)

## v0.67.0

- Rewrite the README for v0.66.0. (`cf3132a`)
- Align the README version with pyproject 0.67.0 (CP2 review fix). (`73e16b4`)

## v0.66.0

- **`MLTGNT_DEFAULT_ENGINE` host-wide default engine** (#3809): new `mltgnt.persona.schema.system_default_engine()` reads `MLTGNT_DEFAULT_ENGINE` on every call (unset/blank -> `SYSTEM_DEFAULT_ENGINE` = `"claude"`; values outside `VALID_ENGINES` raise `ValueError`). `run_persona_prompt`, `format_result_for_persona(engine="")` and `dispatch_decision._normalize_primary_engine_model` use it when no engine is given; an explicit engine always wins. `SYSTEM_DEFAULT_ENGINE` is kept unchanged for compatibility. (`65da7ff`)

## v0.65.0

- Bump ghdag to v0.80.0. (`96804e9`)

## v0.64.0

- Bump ghdag to v0.79.0. (`33ca4b7`)

## v0.63.0

- **`chain_every_run` for chained scheduler jobs** (#347): a `mode: chained` job with `chain_every_run: true` fires right after *every* successful run of its `depends_on` job (previously chained jobs fired once per day via date-marked done files, so chaining after an `interval` job never fired). The upstream job's output text is passed as `ScheduleJob.upstream_output`; `action: skill` appends it to the persona's user message. Such jobs never write done / skipped / failed marks and are never time-triggered by `tick()`. (`4204940`)

## v0.62.0

- Rewrite the README for v0.61.0. (`767679a`)
- Align README version pins with pyproject 0.62.0 (CP2). (`1f9ae9e`)

## v0.61.0

- Bump ghdag to v0.78.0. (`21d31e7`)

## v0.60.0

- Add structural convention tests (#3573). (`26c3c68`)

## v0.59.0

- Bump ghdag to v0.77.0. (`3943c38`)

## v0.58.0

- Bump ghdag to v0.76.0. (`2962ed2`)

## v0.57.0

- Bump ghdag to v0.75.0. (`ee8f3dc`)

## v0.56.0

- Bump ghdag to v0.74.0. (`b005f98`)

## v0.55.0

- Bump ghdag to v0.73.0. (`75cd1f5`)

## v0.54.0

- Bump ghdag to v0.72.0. (`842af34`)

## v0.53.0

- Bump ghdag to v0.71.0. (`3fc247d`)

## v0.52.0

- Bump ghdag to v0.70.0. (`ca7be7b`)

## v0.51.0

- Bump ghdag to v0.69.0. (`997a6fb`)

## v0.50.0

- Bump ghdag to v0.68.0. (`5959381`)

## v0.49.0

- Bump ghdag to v0.66.0. (`6eff144`)

## v0.48.1

- Bump ghdag to v0.65.1. (`0c5a910`)

## v0.48.0

- Bump ghdag to v0.65.0. (`7fe5c6d`)

## v0.47.0

- Bump the ghdag pin from v0.62.0 to v0.63.0. (`014782a`)

## v0.46.0

- Enforce a recursive CJK gate over the source tree. (`448cb0e`)
- Encode the excluded sample persona stem. (`19f55cc`)

## v0.45.0

- Remove CJK from structural source keys. (`44d7d9e`)

## v0.44.0

- **Normalize test fixtures** (#3383, #3337): replace CJK test data with ASCII `LanguagePack` fixtures; the tone cut in `format_persona_body` uses a generic pattern instead of a name-specific literal, and name-specific test data is replaced with synthetic identifiers. (`fa692b8`)
- Enforce a repository-wide CJK fixture gate in tests. (`51cccad`)

## v0.43.0

- Remove `docs/` (the Japanese documents `MLTGNT.md` / `improvement_hub.md`); design documents live only in nexus `docs/MLTGNT.md`. (`3f5d4df`)
- Remove `tools/` (the `mltgnt_fugu` prototype package) and `tests/tools/`; `tools/lint-boundary.sh` moves to `scripts/lint-boundary.sh` (the CI boundary policy lint is kept). (`3e7bde2`)
- **`LanguagePack` dataclass for locale-specific vocabulary** (#3382): `mltgnt.config.language` gains the frozen `LanguagePack` dataclass and a default `JA` instance. Hard-coded localized vocabulary in `deterministic_gate` / `persona/compress` / `persona/formatter` moves into `LanguagePack`, and a `pack=None` argument (`JA` when None) lets callers swap the locale. `persona/registry` `EXCLUDE_STEMS` becomes `frozenset()`, and `list_personas` / `resolve_with_alias` gain an `exclude_stems` argument. The duplicate `_EXCLUDE_PERSONA_STEMS` in `memory/dream/synthesizer` is removed, and `PersonaConfig` gains an `exclude_stems` field. (`c13b2d4`)
- Resolve the ruff SIM300 yoda condition in `test_config.py`. (`59604c3`)

## v0.42.1

- Bump the ghdag pin from v0.61.0 to v0.62.0. (`46ac7b9`)

## v0.42.0

- Translate mltgnt `src` docstrings, log messages and errors to English. (`bb7fe18`)

## v0.41.0

- **Removed unused modules** (#3321 / #3301 sub 6): `mltgnt.loops` / `mltgnt.ooda` / `mltgnt.improvement` / `mltgnt.kpi` / `mltgnt.chat` / `mltgnt.execution` are removed, together with `mltgnt.interfaces.loops` / `ooda` / `chat` (and the ooda-only `dispatch`), `LoopsConfig` / `ChatConfig` and the top-level `run_pipeline`. `BaseRunner` moves to `mltgnt.scheduler.base_runner`. The loops-only `enqueue_step` / `poll_step` are also removed. (`25d94cf`)
- Scrub nexus persona identifiers from docstrings and `EXCLUDE_STEMS`. (`60f30da`)

## v0.40.0

- Translate the test suite to English for OSS quality (#3339). (`0af5700`)
- Strip trailing whitespace in tests for ruff W291 (#3339). (`3935222`)
- Escape the `EXCLUDE_STEMS` sample name in tests for the leak scan (#3339). (`6430617`)

## v0.39.0

- Scrub host persona names from the persona formatter and tests. (`3383204`)

## v0.38.0

- Add media-independent persona and decision layers (#3318). (`595f035`)
- Collapse a nested `if` in the agent layer for ruff SIM102 (#3318). (`8fea525`)

## v0.37.0

- Add a media-independent conversation layer (#3317). (`4fd0606`)
- Fix mypy findings (narrow `Optional` in `session_store`, `thread_index` return type). (`50fc574`)

## v0.36.0

- **Waist contract `TurnInput` / `TurnResult` / `TurnHandler`** (#3286): media-independent boundary data types and the `TurnHandler` Protocol in `mltgnt.interfaces.turn`. The package exports `TurnInput` / `TurnResult` / `TurnHandler` / `Attachment` / `HistoryMessage`. Queue and ledger implementations are not brought in. (`a905123`)

## v0.35.0

- **Media-agnostic routing API** (#3285): new `resolve_persona(text, *, space_id, conversation_id, persona_map, pinned_personas)` and `find_observers_in_space`. `SpacePersonaEntry` is the canonical name and `ChannelPersonaEntry` stays as a backward-compatible alias. The old `resolve_responding_persona` / `find_observers` are deprecated (they are tied to Slack vocabulary such as `channel` / `thread_ts`) and kept as compatibility wrappers that emit `DeprecationWarning`; migrate to `resolve_persona` / `find_observers_in_space`. (`d4dbe26`)

## v0.34.1

- Pin ghdag to v0.61.0. (`197c577`)

## v0.34.0

- Pin ghdag to v0.55.0. (`2f324d3`)
- Align the fanout integration test with the ghdag v0.55.0 API. (`e37db85`)
## v0.33.0

### Changed

- **Pillar 5 back to opt-in** (#3179): V7 only checks types (it does not check that output artifacts exist). Diagnostic files are opt-in via `discover(diagnostics_dir=...)` (when unset, nothing is written to `{base}/_unresolved/`). Result frontmatter is opt-in via `action_args.result_frontmatter: true` (default is `run_result=None`)

## v0.20.0

### Added

- **loops Phase 3 (execution)**: `kind: action` subtasks and host-facing `ActionRequest` / `ActionResult` / `ActionExecutor`. Deterministic actions that match the public `action_schemas` run synchronously with an idempotency key
- **Persona memory**: an optional `MemoryAppender` appends short summaries on plan approval, iteration completion and done/failed (a dedupe key prevents double appends)
- **LLM / watch / replan budgets**: `llm_call_budget_per_loop` (default 200) / `llm_call_budget_per_day` (default 1000, shared per JST day) / `max_watch_subtasks_per_loop` (default 50) / `max_replans_per_loop` (default 20). Exceeding a budget moves the loop to `paused`; an exact-match "resume" message grants a `budget_override`
- **Events**: `action_executed` / `memory_appended` / `memory_append_failed` / `budget_resumed`

### Compatibility

- `schema_version: 1` is kept. Old state restores new fields with defaults. `ActionExecutor` / `MemoryAppender` are optional and do not break existing host construction
- Existing `auto` / `human` / `watch`, approval, comment dialogue and deliverable paths are non-breaking

## v0.19.6

### Added

- **loops Phase 2 (dialogue)**: inbox `kind=comment` is handled with a deterministic status check and LLM classification (`status` / `instruction` / `question` / `chitchat`). Progress queries are answered immediately with `post_progress`, change instructions go to the existing `replanning`, questions get a persona answer, and chitchat is appended to `clarification_context`
- **Settings**: `comment_model` / `max_comments_per_tick` (default 10) / `comment_reply_budget_per_hour` (default 10) / `comment_reply_max_chars` (default 800)
- **Events**: `comment_classified` (`source`: deterministic / llm / budget_fallback) / `comment_replied` / `comment_warning`
- **`render_progress_summary`**: human-readable progress summary without an LLM

### Compatibility

- `HumanChannel` and the Phase 1 watch / replan / approval gate are non-breaking. `schema_version: 1` is kept
- The old bulk `comment_received` supplement path is replaced by dialogue handling (supplements are appended only for chitchat or LLM failure)

## v0.19.5

### Added

- **loops Phase 1 (reactivity)**: `kind: watch` subtasks, a `depends` DAG, local `path_exists` / `path_changed` evaluation (`PathConditionEvaluator`), and host-facing `ConditionEvaluator` / `WatchVerdict`
- **Immediate replan on watch failure**: `replanning` state and `max_replans_per_iteration` (default 3). running / success must be kept
- **Plan approval gate**: Objective `plan_approval` (when unset, `LoopsConfig.plan_approval_default`, default true) and `awaiting_plan_approval`. Approval words are exact full-text matches of `ok` / "approve" / "proceed" / `go`. Human revisions are allowed up to `max_plan_revisions` (default 3) and do not consume `replan_count`
- **Settings**: `watch_root` / `max_replans_per_iteration` / `max_plan_revisions` / `plan_approval_default`
- **Events**: `watch_polled` / `replan_triggered` / `plan_proposed` / `plan_approved` / `plan_revised`

### Compatibility

- `schema_version: 1` is kept. v0.19.4 state (without the added keys) loads with defaults. A missing depends key is normalized to sequential dependencies
- The existing `auto` / `human` submit -> poll -> evaluate path is non-breaking. GitHub Issue/PR/label evaluation lives on the host side (#2585)

## v0.19.4

### Added

- **loops single deliverable contract**: `state_dir/<loop_id>/deliverable.md` is the canonical deliverable, initialized from the Objective body by `start_loop`. auto subtasks edit the same file step by step, and evaluate uses `result_summary` and a deliverable excerpt as input
- **`HumanChannel.post_progress` / `post_deliverable`**: host notification contract for plan, progress and deliverable notices (`progress_notify` can suppress progress only)
- **Observation events**: `state_change` / `question_asked` / `subtask_submitted` / `subtask_done` / `deliverable_updated`
- **`Subtask.result_summary` / `result_filename`**: backward-compatible fields for evaluation and notification (old state restores them as empty strings)

### Compatibility

- Existing `result` / `submission` / HumanChannel methods, state names and schema_version=1 are kept. The nexus-side Slack/diary implementation is #2582

## v0.19.3

### Fixed

- **Missing `close_thread` on loops failed termination**: when a loop moves to `failed` (e.g. after consecutive errors), `HumanChannel.close_thread` is always called through the same finalize path as done / cancelled, so no pending thread is left on the host side
- **Ingest inbox `kind: "comment"`**: user messages outside a pending question are appended to `clarification_context` as `Supplement: <text>` and a `comment_received` event is recorded (the same message_id is never consumed twice)

## v0.19.0

### BREAKING

- **Auto-start by placing an Objective is removed**: placing a `.md` in `objectives_dir` no longer creates loop state. Loops start only by consuming requests in `state_dir/requests/*.json`.
- **Migration order**: install this release (the mltgnt consumer) first, and switch the nexus-side request producer / Slack wiring (#2560) **afterwards**.

### Added

- **`ensure_frontmatter`**: deterministically fills only missing `id` / `title` / `status` / `max_iterations` (`agent` is not filled)
- **`mltgnt.loops.requests`**: validation and listing of start-request JSON, with isolation into `consumed/` / `corrupt/`
- **`LoopsEngine.start_loop(..., thread=)`**: the request thread (`HumanThreadRef`) is carried into the initial state. The existing `start_loop(objective)` stays compatible
- **`store.archive_terminal_state`**: moves terminal state to `state_dir/archive/` so a new request can start the loop again

### Compatibility

- Restoring non-terminal state, cancellation by deleting the Objective / `status: cancelled`, and the content hash change warning are kept.
- The public Protocols (`interfaces/loops.py`) and `LoopsConfig` fields are unchanged.

## v0.18.0

### Added

- **`mltgnt.loops`**: Objective-driven loop execution (clarify -> decompose -> execute -> evaluate)
- **`LoopsComponent`**: Objective snapshot polling compliant with `DaemonComponent` (default 10 seconds)
- **`LoopsConfig`**: objectives/state/status/jobs paths, LLM/subtask engines, limits
- **`HumanChannel` / `SubtaskExecutor` Protocol**: Slack/ghdag implementations live on the host (nexus #2512) side
- **`enqueue_step` / `poll_step`**: non-blocking subtask enqueue and completion check in ghdag_bridge
- **status Markdown**: writes the human-readable current state to `<status_dir>/<loop_id>.md`

### Compatibility

- Backward compatible. No changes to the existing scheduler / chat / OODA APIs.
- nexus host wiring is implemented separately in #2512.

### Operational limits

- `max_iterations`: 1..10 (default 5)
- `max_clarify_rounds`: 1..3 (default 3)
- `max_subtasks_per_iteration`: 1..5 (default 5)
- `subtask_timeout_sec`: 1800 seconds (30 minutes)

## Phase Progress

### Phase D: exit_code routing ✓
- SkillRunResult.exit_code -> ExitStatus enum conversion implemented
- scheduler permission pass-through (v0.15.1)
- ⚠️ exit_code propagation to enqueue_dag() child tasks is not supported yet (#2235)

### Phase E: side_effects audit ⚠️ In Progress
- SkillMeta.side_effects declaration exists. The measuring audit wrapper is not implemented (#2234)
- BaseRunner ABC extraction and ActDispatcher Protocol unification (v0.16.0)
- Removal of the deprecated compact() / needs_compaction() public APIs (planned)

### Phase F: pipe composition runtime ⚠️ Not Started
- typecheck_dag() exists but skips everything when skill_io != "v1" (silent compatibility mode)
- Making skill_io: v1 explicit and enforcing type checks has not started

## v0.15.1

### Added

- scheduler permission pass-through: `action_args.permission` is passed through `enqueue_and_wait` to `StepConfig.permission`

## v0.10.0

### Removed (BREAKING): deprecated APIs

The following APIs, which emitted DeprecationWarning in v0.9.x, have been removed.

**chat module**
- `mltgnt.chat.models` -> import directly from `mltgnt.interfaces.types`
- `mltgnt.chat.run_chat()` -> use `run_pipeline()`

**memory module**
- `mltgnt.memory.read_memory_agentic()` -> use `read_memory_iterative()`
- `mltgnt.memory._compaction` -> import directly from `mltgnt.memory.compaction`
- `mltgnt.memory.api.normalize_source_prefix()` -> removed (inline it at the call site)

**persona / agent modules**
- `mltgnt.agent._parse` acceptance of JSON without an args key -> the `{"tool": str, "args": dict}` form is required
- flat keys (`chat_model`, `slack`) in `mltgnt.persona.schema` -> use the `ops:` namespace
- `ops.chat_model` in `mltgnt.persona.schema` -> use `ops.engine` / `ops.model`
- `Persona.WEIGHT_MAP` / `Persona.ops_config` / `Persona.slack_post_kwargs()` / `Persona.delegate_ack()` -> removed
- `legacy_keys` warning in `validate_persona()` / `validate_fm()` -> removed

**scheduler module**
- `mltgnt.scheduler.ghdag_bridge` -> import directly from `mltgnt.bridges.ghdag_bridge`
