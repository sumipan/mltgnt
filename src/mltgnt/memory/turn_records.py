"""Episode dedupe keys and tool trace formatting for turn records."""
from __future__ import annotations

from datetime import datetime

TOOL_TRACE_RESULT_MAX_CHARS = 500
TOOL_LINE_PREFIX = "[tool: "
RESULT_LINE_PREFIX = "[result: "

# Source names (stored bare, ``^[a-z0-9-]+$``) and dedupe key prefixes. The key
# prefixes stay as they are so migrated lines keep matching new writes.
DIRECT_DEDUPE_PREFIX = "direct-chat"
LEGACY_DIRECT_DEDUPE_PREFIX = "slack-direct"
LEGACY_OBSERVE_DEDUPE_PREFIX = "slack-observe"
LEGACY_DIRECT_SOURCE_TAG = "slack"
LEGACY_OBSERVE_SOURCE_TAG = "slack-observe"
SCHEDULED_SOURCE_TAG = "scheduled"
PATROL_SOURCE_TAG = "patrol"


def format_tool_trace_block(tool_trace: list[dict]) -> str:
    """Convert tool_trace into [tool: ...] / [result: ...] lines."""
    lines = []
    for entry in tool_trace:
        tool_name = entry.get("tool", "")
        args = entry.get("args", {})
        result = entry.get("result", "")
        args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
        lines.append(f"{TOOL_LINE_PREFIX}{tool_name}({args_str})]")
        result_str = str(result)
        if len(result_str) > TOOL_TRACE_RESULT_MAX_CHARS:
            result_str = result_str[:TOOL_TRACE_RESULT_MAX_CHARS] + "…(truncated)"
        lines.append(f"{RESULT_LINE_PREFIX}{result_str}]")
    return "\n".join(lines)


def observe_dedupe_key(space_id: str, message_id: str, observer_persona_stem: str) -> str:
    """Dedupe key for observation memory (legacy prefix kept)."""
    return f"{LEGACY_OBSERVE_DEDUPE_PREFIX}:{space_id}:{message_id}:{observer_persona_stem}"


def direct_dedupe_base(space_id: str, thread_key: str, message_id: str) -> str:
    """Dedupe base for direct-reply memory (legacy prefix kept)."""
    return f"{LEGACY_DIRECT_DEDUPE_PREFIX}:{space_id}:{thread_key}:{message_id}"


def scheduled_dedupe_base(job_id: str, fired_at: datetime) -> str:
    """Dedupe base for scheduled-task memory (legacy prefix and isoformat kept)."""
    return f"scheduled:{job_id}:{fired_at.isoformat(timespec='seconds')}"


def patrol_dedupe_key(job_id: str, post_id: str) -> str:
    """Dedupe key for patrol assistant memory lines."""
    return f"patrol:{job_id}:{post_id}"
