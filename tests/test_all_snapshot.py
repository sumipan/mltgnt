"""Snapshot tests for __all__ of all public modules (Issue #1300 P1-1)."""
from __future__ import annotations

import importlib

import pytest

EXPECTED_ALL: dict[str, list[str]] = {
    "mltgnt": [],
    "mltgnt.memory": [
        "MemoryEntry",
        "MemoryToolExecutor",
        "append_memory_entry",
        "append_turn_episodes",
        "build_memory_context",
        "memory_file_path",
        "parse_jsonl",
        "persona_memory_lock",
        "read_memory_tail_text",
        "serialize_entry",
    ],
    "mltgnt.skill": [
        "SkillMeta",
        "discover",
        "load",
        "missing_requires",
        "run",
    ],
    "mltgnt.agent": [
        "GhdagSkillRunner",
        "LLMCaller",
        "SkillRunner",
        "ToolExecutor",
        "WorkLoopConfig",
        "WorkLoopDeadline",
        "build_plan_prompt",
        "is_plan_prompt",
        "parse_plan",
        "run_skill_contract",
        "run_work_loop",
    ],
    "mltgnt.bridges": [
        "ghdag_bridge",
    ],
    "mltgnt.routing": [
        "SpacePersonaEntry",
        "load_channel_persona_map",
    ],
    "mltgnt.routing.agentic_discover": [
        "AgenticSkillDiscoverer",
        "DiscoverResult",
    ],
    "mltgnt.persona": [
        "Persona",
        "PersonaValidationError",
        "load_persona",
        "run_persona_prompt",
    ],
    "mltgnt.interfaces": [
        "PersonaProtocol",
    ],
    "mltgnt.interfaces.hub": [
        "HubAddress",
        "HubDisplay",
        "HubMessage",
        "HubTransport",
        "format_author",
        "parse_author",
        "split_sender_prefix",
    ],
    "mltgnt.scheduler": [
        "Outcome",
        "PersonaScheduler",
        "ScheduleJob",
        "atomic_write_text",
    ],
    "mltgnt.daemon": [
        "DaemonComponent",
    ],
    "mltgnt.config": [
        "ConversationConfig",
        "HostRoots",
        "MemoryConfig",
        "PersonaConfig",
        "SchedulerConfig",
        "SkillConfig",
        "set_host_roots",
        "set_skill_config",
    ],
    "mltgnt.conversation": [
        "configure",
        "session_compact",
        "session_store",
        "thread_index",
        "thread_persona_store",
        "thread_queue",
    ],
    "mltgnt.conversation.session_compact": [
        "CompactionResult",
        "compact",
        "configure_llm_factory",
        "needs_compaction",
    ],
    "mltgnt.conversation.session_store": [
        "SessionRecord",
        "append_turn",
        "configure_paths",
        "configure_resume_check",
        "latest_session",
        "sessions_dir",
    ],
    "mltgnt.conversation.thread_index": [
        "register_bot_post",
    ],
    "mltgnt.conversation.thread_persona_store": [
        "configure_on_set",
        "load",
        "set_persona",
    ],
    "mltgnt.conversation.thread_queue": [
        "THREAD_QUEUE_DIR",
        "admit",
        "read_state",
        "running_conversations",
    ],
    "mltgnt.exceptions": [
        "ConfigError",
        "DependencyError",
        "MltgntError",
    ],
}


@pytest.mark.parametrize("module_path,expected", EXPECTED_ALL.items())
def test_all_snapshot(module_path: str, expected: list[str]) -> None:
    mod = importlib.import_module(module_path)
    actual = sorted(getattr(mod, "__all__", []))
    assert actual == sorted(expected), (
        f"{module_path}.__all__ changed.\n"
        f"  Added: {set(actual) - set(expected)}\n"
        f"  Removed: {set(expected) - set(actual)}"
    )


@pytest.mark.parametrize(
    "import_stmt",
    [
        pytest.param("from mltgnt.interfaces import SlackClientProtocol", id="SlackClientProtocol"),
        pytest.param("from mltgnt.routing import ChannelPersonaEntry", id="ChannelPersonaEntry"),
        pytest.param("from mltgnt.scheduler import _hash_offset", id="_hash_offset"),
        pytest.param("from mltgnt.conversation import fake_media", id="fake_media"),
        pytest.param("from mltgnt.conversation import get_config", id="conversation-get_config"),
        pytest.param("from mltgnt.conversation import Attachment", id="conversation-Attachment"),
        pytest.param("from mltgnt.conversation import HistoryMessage", id="conversation-HistoryMessage"),
        pytest.param("from mltgnt.conversation import TurnInput", id="conversation-TurnInput"),
        pytest.param("from mltgnt.conversation import TurnResult", id="conversation-TurnResult"),
        pytest.param("from mltgnt.conversation import ConversationConfig", id="conversation-ConversationConfig"),
        pytest.param("from mltgnt.conversation.session_store import record_session", id="session_store-record_session"),
        pytest.param(
            "from mltgnt.conversation.thread_queue import drain_to_turn_input",
            id="thread_queue-drain_to_turn_input",
        ),
        pytest.param(
            "from mltgnt.conversation.thread_queue import drained_entries_meta",
            id="thread_queue-drained_entries_meta",
        ),
        pytest.param("from mltgnt.conversation.thread_queue import record_job", id="thread_queue-record_job"),
        pytest.param(
            "from mltgnt.conversation.thread_queue import record_job_by_key",
            id="thread_queue-record_job_by_key",
        ),
        pytest.param(
            "from mltgnt.conversation.thread_queue import set_config_provider",
            id="thread_queue-set_config_provider",
        ),
        pytest.param(
            "from mltgnt.conversation.thread_queue import set_lock_registry",
            id="thread_queue-set_lock_registry",
        ),
        pytest.param("from mltgnt.interfaces import ChatInput", id="interfaces-ChatInput"),
        pytest.param("from mltgnt.interfaces import ChatOutput", id="interfaces-ChatOutput"),
        pytest.param("from mltgnt.interfaces import Attachment", id="interfaces-Attachment"),
        pytest.param("from mltgnt.interfaces import HistoryMessage", id="interfaces-HistoryMessage"),
        pytest.param("from mltgnt.interfaces import TurnHandler", id="interfaces-TurnHandler"),
        pytest.param("from mltgnt.interfaces import TurnInput", id="interfaces-TurnInput"),
        pytest.param("from mltgnt.interfaces import TurnResult", id="interfaces-TurnResult"),
        pytest.param("from mltgnt.interfaces import HubAddress", id="interfaces-HubAddress"),
        pytest.param("from mltgnt.interfaces import HubMessage", id="interfaces-HubMessage"),
        pytest.param("from mltgnt.interfaces import HubTransport", id="interfaces-HubTransport"),
        pytest.param("from mltgnt.routing import RoutingRule", id="routing-RoutingRule"),
        pytest.param("from mltgnt.routing import evaluate", id="routing-evaluate"),
        pytest.param("from mltgnt.routing import extract_json_object", id="routing-extract_json_object"),
        pytest.param(
            "from mltgnt.routing import TRIAGE_PROFILE_MAX_CHARS",
            id="routing-TRIAGE_PROFILE_MAX_CHARS",
        ),
        pytest.param("from mltgnt.routing import detect_nickname", id="routing-detect_nickname"),
        pytest.param("from mltgnt.routing import extract_triage_section", id="routing-extract_triage_section"),
        pytest.param("from mltgnt.routing import find_observers_in_space", id="routing-find_observers_in_space"),
        pytest.param(
            "from mltgnt.routing import prepare_profile_for_triage",
            id="routing-prepare_profile_for_triage",
        ),
        pytest.param("from mltgnt.routing import resolve_persona", id="routing-resolve_persona"),
        pytest.param(
            "from mltgnt.routing.triage import extract_json_object",
            id="routing.triage-extract_json_object",
        ),
        pytest.param("from mltgnt import read_memory_iterative", id="mltgnt-read_memory_iterative"),
        pytest.param("from mltgnt import read_memory_with_sufficiency_check", id="mltgnt-read_memory_with_sufficiency_check"),
        pytest.param("from mltgnt import DreamSection", id="mltgnt-DreamSection"),
        pytest.param("from mltgnt import DreamSummary", id="mltgnt-DreamSummary"),
        pytest.param("from mltgnt import read_dream", id="mltgnt-read_dream"),
        pytest.param("from mltgnt import write_dream", id="mltgnt-write_dream"),
        pytest.param("from mltgnt import list_personas", id="mltgnt-list_personas"),
        pytest.param("from mltgnt import validate_persona", id="mltgnt-validate_persona"),
        pytest.param("from mltgnt import ChatOutput", id="mltgnt-ChatOutput"),
        pytest.param("from mltgnt import Message", id="mltgnt-Message"),
        pytest.param("from mltgnt import PersonaProtocol", id="mltgnt-PersonaProtocol"),
        pytest.param("from mltgnt import read_memory_by_relevance", id="mltgnt-read_memory_by_relevance"),
        pytest.param("from mltgnt import Persona", id="mltgnt-Persona"),
        pytest.param("from mltgnt import load_persona", id="mltgnt-load_persona"),
        pytest.param("from mltgnt import run_persona_prompt", id="mltgnt-run_persona_prompt"),
        pytest.param("from mltgnt import ChatInput", id="mltgnt-ChatInput"),
        pytest.param("from mltgnt import AgentResult", id="mltgnt-AgentResult"),
        pytest.param("from mltgnt import AgentRunner", id="mltgnt-AgentRunner"),
        pytest.param("from mltgnt import PersonaScheduler", id="mltgnt-PersonaScheduler"),
        pytest.param("from mltgnt import ScheduleJob", id="mltgnt-ScheduleJob"),
        pytest.param("from mltgnt.agent import DefaultReflexionEvaluator", id="mltgnt-agent-DefaultReflexionEvaluator"),
        pytest.param("from mltgnt.agent import FINISH_TOOL", id="mltgnt-agent-FINISH_TOOL"),
        pytest.param("from mltgnt.agent import Plan", id="mltgnt-agent-Plan"),
        pytest.param("from mltgnt.agent import PlanItem", id="mltgnt-agent-PlanItem"),
        pytest.param("from mltgnt.agent import REFLEXION_EXHAUSTED_TOOL", id="mltgnt-agent-REFLEXION_EXHAUSTED_TOOL"),
        pytest.param("from mltgnt.agent import RepeatGuard", id="mltgnt-agent-RepeatGuard"),
        pytest.param("from mltgnt.agent import TrackingCaller", id="mltgnt-agent-TrackingCaller"),
        pytest.param("from mltgnt.agent import WorkLoopOutcome", id="mltgnt-agent-WorkLoopOutcome"),
        pytest.param("from mltgnt.agent import make_skill_tool", id="mltgnt-agent-make_skill_tool"),
        pytest.param("from mltgnt.agent import DirectAgentResult", id="mltgnt-agent-DirectAgentResult"),
        pytest.param("from mltgnt.agent import DispatchDecision", id="mltgnt-agent-DispatchDecision"),
        pytest.param("from mltgnt.agent import MODE_DELEGATE", id="mltgnt-agent-MODE_DELEGATE"),
        pytest.param("from mltgnt.agent import MODE_REPLY", id="mltgnt-agent-MODE_REPLY"),
        pytest.param("from mltgnt.agent import make_dispatch_decision", id="mltgnt-agent-make_dispatch_decision"),
        pytest.param("from mltgnt.agent import MemoryWorkerResult", id="mltgnt-agent-MemoryWorkerResult"),
        pytest.param("from mltgnt.agent import PreflightContext", id="mltgnt-agent-PreflightContext"),
        pytest.param("from mltgnt.agent import SkillWorkerResult", id="mltgnt-agent-SkillWorkerResult"),
        pytest.param("from mltgnt.agent import run_preflight", id="mltgnt-agent-run_preflight"),
        pytest.param("from mltgnt.agent import extract_artifact_references", id="mltgnt-agent-extract_artifact_references"),
        pytest.param("from mltgnt.agent import has_work_request", id="mltgnt-agent-has_work_request"),
        pytest.param("from mltgnt.agent import is_create_request", id="mltgnt-agent-is_create_request"),
        pytest.param("from mltgnt.agent import match_deferred_promise", id="mltgnt-agent-match_deferred_promise"),
        pytest.param("from mltgnt.agent import should_force_delegate", id="mltgnt-agent-should_force_delegate"),
        pytest.param("from mltgnt.agent import should_preempt_delegate", id="mltgnt-agent-should_preempt_delegate"),
        pytest.param("from mltgnt.bridges import MltgntHooks", id="mltgnt-bridges-MltgntHooks"),
        pytest.param("from mltgnt.bridges import call_llm", id="mltgnt-bridges-call_llm"),
        pytest.param("from mltgnt.bridges import create_audit_writer", id="mltgnt-bridges-create_audit_writer"),
        pytest.param("from mltgnt.bridges import md_write", id="mltgnt-bridges-md_write"),
        pytest.param("from mltgnt.bridges import hooks_adapter", id="mltgnt-bridges-hooks_adapter"),
        pytest.param("from mltgnt.bridges import DagStep", id="mltgnt-bridges-DagStep"),
        pytest.param("from mltgnt.bridges import md_read", id="mltgnt-bridges-md_read"),
        pytest.param("from mltgnt.skill import match", id="mltgnt-skill-match"),
        pytest.param("from mltgnt.skill import build_extra_context", id="mltgnt-skill-build_extra_context"),
        pytest.param("from mltgnt.skill import SkillFile", id="mltgnt-skill-SkillFile"),
        pytest.param("from mltgnt.skill import SkillRegistry", id="mltgnt-skill-SkillRegistry"),
        pytest.param("from mltgnt.skill import ArtifactSpec", id="mltgnt-skill-ArtifactSpec"),
        pytest.param("from mltgnt.skill import ProducesSpec", id="mltgnt-skill-ProducesSpec"),
        pytest.param("from mltgnt.skill import ConsumesSpec", id="mltgnt-skill-ConsumesSpec"),
        pytest.param("from mltgnt.skill import SkillRunResult", id="mltgnt-skill-SkillRunResult"),
        pytest.param("from mltgnt.skill import SkillMatchResult", id="mltgnt-skill-SkillMatchResult"),
        pytest.param("from mltgnt.skill import lint_skill_meta", id="mltgnt-skill-lint_skill_meta"),
        pytest.param("from mltgnt.persona import format_result_for_persona", id="mltgnt-persona-format_result_for_persona"),
        pytest.param("from mltgnt.persona import list_personas", id="mltgnt-persona-list_personas"),
        pytest.param("from mltgnt.persona import validate_persona", id="mltgnt-persona-validate_persona"),
        pytest.param("from mltgnt.persona import compress_heavy_to_light", id="mltgnt-persona-compress_heavy_to_light"),
        pytest.param("from mltgnt.persona import regenerate_light_block", id="mltgnt-persona-regenerate_light_block"),
        pytest.param("from mltgnt.persona import PersonaContext", id="mltgnt-persona-PersonaContext"),
        pytest.param("from mltgnt.persona import format_persona_body", id="mltgnt-persona-format_persona_body"),
        pytest.param("from mltgnt.scheduler import SchedulePaths", id="mltgnt-scheduler-SchedulePaths"),
        pytest.param("from mltgnt.scheduler import load_schedule_jobs", id="mltgnt-scheduler-load_schedule_jobs"),
        pytest.param("from mltgnt.daemon import PidLock", id="mltgnt-daemon-PidLock"),
        pytest.param("from mltgnt.daemon import SkillWatcherComponent", id="mltgnt-daemon-SkillWatcherComponent"),
        pytest.param("from mltgnt.config import EN", id="mltgnt-config-EN"),
        pytest.param(
            "from mltgnt.bridges.ghdag_bridge import DagStep",
            id="ghdag_bridge-DagStep",
        ),
        pytest.param(
            "from mltgnt.bridges.ghdag_bridge import SkillIOTypeError",
            id="ghdag_bridge-SkillIOTypeError",
        ),
        pytest.param(
            "from mltgnt.bridges.ghdag_bridge import compose_pipeline",
            id="ghdag_bridge-compose_pipeline",
        ),
        pytest.param(
            "from mltgnt.bridges.ghdag_bridge import typecheck_dag",
            id="ghdag_bridge-typecheck_dag",
        ),
        pytest.param(
            "from mltgnt.bridges.ghdag_bridge import run_dag",
            id="ghdag_bridge-run_dag",
        ),
        pytest.param(
            "from mltgnt.skill.matcher import match_pipeline",
            id="matcher-match_pipeline",
        ),
        pytest.param(
            "from mltgnt.skill.matcher import split_pipe_segments",
            id="matcher-split_pipe_segments",
        ),
    ],
)
def test_removed_public_names_raise_import_error(import_stmt: str) -> None:
    """Issue #8550 AC-1."""
    with pytest.raises(ImportError):
        exec(import_stmt, {"__builtins__": __builtins__}, {})

def test_removed_names_not_in_all() -> None:
    """Issue #8633: names kept on module but dropped from __all__."""
    import mltgnt.config.language as language
    import mltgnt.scheduler.actions.dream as dream_mod

    assert "EN" not in language.__all__
    assert "run_dream_action" not in dream_mod.__all__

