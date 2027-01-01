"""Media layer (Slack / WebChat implementations live in submodules)."""

from mltgnt.config.language import is_cancel_request
from mltgnt.interfaces import id_map
from mltgnt.media._core.bridge import MediaBridge
from mltgnt.media._core.component import MediaBridgeComponent
from mltgnt.media._core.config import MediaConfig
from mltgnt.media._core.hooks import HookRegistry
from mltgnt.media._core.reply_recorder import record_thread_replies
from mltgnt.media._core.types import MediaEvent, MediaReaction

__all__: list[str] = [
    "HookRegistry",
    "MediaBridge",
    "MediaBridgeComponent",
    "MediaConfig",
    "MediaEvent",
    "MediaReaction",
    "id_map",
    "is_cancel_request",
    "record_thread_replies",
]
