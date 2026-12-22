"""Media layer (Slack / WebChat implementations live in submodules)."""

from mltgnt.config.language import is_approval, is_cancel_request
from mltgnt.interfaces import id_map
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.media._core.component import MediaBridgeComponent
from mltgnt.media._core.config import MediaConfig
from mltgnt.media._core.hooks import HookRegistry
from mltgnt.media._core.pending import PendingStore
from mltgnt.media._core.reply_recorder import record_thread_replies
from mltgnt.media._core.sanitizer import (
    dedupe_trailing_repeated_block,
    extract_final_assistant_text,
    sanitize_result_body,
    strip_leading_paragraphs,
    strip_status_lines,
)
from mltgnt.media._core.types import MediaEvent

__all__: list[str] = [
    "HookRegistry",
    "MediaBridge",
    "MediaBridgeComponent",
    "MediaConfig",
    "MediaEvent",
    "dedupe_trailing_repeated_block",
    "extract_final_assistant_text",
    "id_map",
    "is_cancel_request",
    "record_thread_replies",
    "sanitize_result_body",
    "strip_leading_paragraphs",
]
