"""Public surface for mltgnt.media (#5037)."""
from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

MEDIA_PUBLIC_NAMES: tuple[str, ...] = (
    "AWAITING_STATE",
    "CATCHUP_STATES",
    "DeliveryReconciler",
    "ExecDoneHandler",
    "HookRegistry",
    "MediaBridge",
    "MediaBridgeComponent",
    "MediaConfig",
    "MediaEvent",
    "PendingStore",
    "PENDING_KEY",
    "PlanGate",
    "PlanState",
    "ProgressState",
    "ProgressWatcher",
    "catchup_pending_on_startup",
    "dedupe_trailing_repeated_block",
    "enqueue_or_report",
    "expire_pending",
    "extract_final_assistant_text",
    "finalize_progress",
    "id_map",
    "is_approval",
    "is_cancel_request",
    "iter_pending_with_done",
    "sanitize_result_body",
    "strip_leading_paragraphs",
    "strip_status_lines",
    "summarize_tool_use_block",
)

_CORE_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("MediaBridge", "mltgnt.media._core.bridge", "MediaBridge"),
    ("MediaBridgeComponent", "mltgnt.media._core.component", "MediaBridgeComponent"),
    ("HookRegistry", "mltgnt.media._core.hooks", "HookRegistry"),
    ("PendingStore", "mltgnt.media._core.pending", "PendingStore"),
    ("ProgressState", "mltgnt.media._core.progress", "ProgressState"),
    ("finalize_progress", "mltgnt.media._core.progress", "finalize_progress"),
    ("id_map", "mltgnt.interfaces", "id_map"),
    ("summarize_tool_use_block", "mltgnt.media._core.progress", "summarize_tool_use_block"),
    ("PlanGate", "mltgnt.media._core.plan_gate", "PlanGate"),
    ("PlanState", "mltgnt.media._core.plan_gate", "PlanState"),
    ("AWAITING_STATE", "mltgnt.media._core.plan_gate", "AWAITING_STATE"),
    ("PENDING_KEY", "mltgnt.media._core.plan_gate", "PENDING_KEY"),
    ("expire_pending", "mltgnt.media._core.plan_gate", "expire_pending"),
    ("is_approval", "mltgnt.media._core.plan_gate", "is_approval"),
    ("MediaConfig", "mltgnt.media._core.config", "MediaConfig"),
    ("MediaEvent", "mltgnt.media._core.types", "MediaEvent"),
    ("CATCHUP_STATES", "mltgnt.media._core.watchers", "CATCHUP_STATES"),
    ("DeliveryReconciler", "mltgnt.media._core.watchers", "DeliveryReconciler"),
    ("ExecDoneHandler", "mltgnt.media._core.watchers", "ExecDoneHandler"),
    ("ProgressWatcher", "mltgnt.media._core.watchers", "ProgressWatcher"),
    ("catchup_pending_on_startup", "mltgnt.media._core.watchers", "catchup_pending_on_startup"),
    ("iter_pending_with_done", "mltgnt.media._core.watchers", "iter_pending_with_done"),
    ("is_cancel_request", "mltgnt.media._core.cancel", "is_cancel_request"),
    ("enqueue_or_report", "mltgnt.media._core.enqueue_guard", "enqueue_or_report"),
    (
        "dedupe_trailing_repeated_block",
        "mltgnt.media._core.sanitizer",
        "dedupe_trailing_repeated_block",
    ),
    (
        "extract_final_assistant_text",
        "mltgnt.media._core.sanitizer",
        "extract_final_assistant_text",
    ),
    ("sanitize_result_body", "mltgnt.media._core.sanitizer", "sanitize_result_body"),
    ("strip_leading_paragraphs", "mltgnt.media._core.sanitizer", "strip_leading_paragraphs"),
    ("strip_status_lines", "mltgnt.media._core.sanitizer", "strip_status_lines"),
)


@pytest.mark.parametrize("public_name,mod_path,attr", _CORE_SOURCES)
def test_media_public_symbols_match_core(public_name: str, mod_path: str, attr: str) -> None:
    import mltgnt.media as media

    core_mod = importlib.import_module(mod_path)
    assert getattr(media, public_name) is getattr(core_mod, attr)


def test_media_exports_component_and_id_map() -> None:
    """MediaBridgeComponent and id_map are importable from mltgnt.media (#7430)."""
    from mltgnt.media import MediaBridgeComponent, id_map

    from mltgnt.interfaces import id_map as interfaces_id_map
    from mltgnt.media._core.component import MediaBridgeComponent as CoreComponent

    assert MediaBridgeComponent is CoreComponent
    assert id_map is interfaces_id_map


def test_media_exports_id_map_from_interfaces_only() -> None:
    """Issue #8540: public id_map is the interfaces module; deep path is removed."""
    import mltgnt.interfaces.id_map as interfaces_id_map
    from mltgnt.media import id_map as media_id_map

    assert media_id_map is interfaces_id_map
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("mltgnt.media._core.id_map")


def test_media_all_lists_component_and_id_map() -> None:
    """__all__ lists MediaBridgeComponent and id_map (#7430)."""
    import mltgnt.media as media

    assert "MediaBridgeComponent" in media.__all__
    assert "id_map" in media.__all__


def test_import_media_does_not_load_slack_or_webchat_submodules() -> None:
    code = (
        "import mltgnt.media; import sys; "
        "assert 'mltgnt.media.slack' not in sys.modules; "
        "assert 'mltgnt.media.webchat' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env={**dict(**__import__("os").environ), "PYTHONPATH": "src"},
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# Issue #8631 — trim unused ``__all__`` entries on submodules.


_REMOVED_FROM_MODULE_ALL: tuple[tuple[str, str], ...] = (
    ("mltgnt.media._core.cancel", "CancelOutcome"),
    ("mltgnt.media._core.cancel", "find_pending_uids"),
    ("mltgnt.media._core.cancel", "handle_cancel"),
    ("mltgnt.media._core.cancel", "is_cancel_request"),
    ("mltgnt.media._core.component", "MediaBridgeComponent"),
    ("mltgnt.media._core.enqueue_guard", "enqueue_or_report"),
    ("mltgnt.media._core.jsonl_store", "KINDS"),
    ("mltgnt.media._core.jsonl_store", "MESSAGE_KINDS"),
    ("mltgnt.media._core.jsonl_store", "JsonlMessageStore"),
    ("mltgnt.media._core.jsonl_store", "MemoryMessageStore"),
    ("mltgnt.media._core.pending", "PendingStore"),
    ("mltgnt.media._core.plan_gate", "AWAITING_STATE"),
    ("mltgnt.media._core.plan_gate", "PENDING_KEY"),
    ("mltgnt.media._core.plan_gate", "PlanGate"),
    ("mltgnt.media._core.plan_gate", "PlanState"),
    ("mltgnt.media._core.plan_gate", "expire_pending"),
    ("mltgnt.media._core.plan_gate", "is_approval"),
    ("mltgnt.media._core.progress", "ProgressState"),
    ("mltgnt.media._core.progress", "finalize_progress"),
    ("mltgnt.media._core.progress", "status_for_done_marker"),
    ("mltgnt.media._core.progress", "status_label"),
    ("mltgnt.media._core.progress", "summarize_tool_use_block"),
    ("mltgnt.media._core.progress", "summarize_work_loop_step"),
    ("mltgnt.media._core.sanitizer", "dedupe_trailing_repeated_block"),
    ("mltgnt.media._core.sanitizer", "extract_final_assistant_text"),
    ("mltgnt.media._core.sanitizer", "sanitize_result_body"),
    ("mltgnt.media._core.sanitizer", "strip_leading_paragraphs"),
    ("mltgnt.media._core.sanitizer", "strip_status_lines"),
    ("mltgnt.media._core.thread_reactions", "acknowledge_drained"),
    ("mltgnt.media._core.thread_reactions", "status_for_admission"),
    ("mltgnt.media._core.types", "OutboundMessage"),
    ("mltgnt.media._core.watchers", "CATCHUP_STATES"),
    ("mltgnt.media._core.watchers", "DeliveryReconciler"),
    ("mltgnt.media._core.watchers", "ExecDoneHandler"),
    ("mltgnt.media._core.watchers", "ProgressWatcher"),
    ("mltgnt.media._core.watchers", "catchup_pending_on_startup"),
    ("mltgnt.media._core.watchers", "iter_pending_with_done"),
    ("mltgnt.media.hub.config", "_default_outbound_filter"),
    ("mltgnt.media.hub.guard", "GuardVerdict"),
    ("mltgnt.media.hub.guard", "check"),
    ("mltgnt.media.hub.inbound", "to_media_event"),
    ("mltgnt.media.hub.server", "create_app"),
    ("mltgnt.media.hub.server", "parse_cursor"),
    ("mltgnt.media.hub.server", "purge_expired_daily_files"),
    ("mltgnt.media.matrix.client", "MatrixClient"),
    ("mltgnt.media.matrix.client", "UrllibMatrixTransport"),
    ("mltgnt.media.matrix.inbound", "to_media_event"),
    ("mltgnt.media.matrix.markdown", "to_html"),
    ("mltgnt.media.matrix.subscriber", "MatrixSubscriber"),
    ("mltgnt.media.slack.config", "DEFAULT_STATUS_REACTIONS"),
    ("mltgnt.media.slack.inbound", "files_to_attachments"),
    ("mltgnt.media.webchat.app", "parse_event_id"),
    ("mltgnt.media.webchat.app", "safe_asset_path"),
    ("mltgnt.media.webchat.config", "ResolvedWebChatChannel"),
    ("mltgnt.media.webchat.config", "validate_header_meters_url"),
    ("mltgnt.media.webchat.files", "CONTENT_TYPES"),
    ("mltgnt.media.webchat.files", "WebChatFiles"),
    ("mltgnt.media.webchat.files", "content_type_for"),
    ("mltgnt.media.webchat.inbound", "DEFAULT_AUTHOR"),
    ("mltgnt.media.webchat.inbound", "MAX_FILES"),
    ("mltgnt.media.webchat.inbound", "file_entries"),
    ("mltgnt.media.webchat.inbound", "to_media_event"),
    ("mltgnt.media.webchat.push", "PushSubscriptionStore"),
    ("mltgnt.media.webchat.push", "PushWorker"),
    ("mltgnt.media.webchat.push", "build_notification_payload"),
    ("mltgnt.media.webchat.push", "push_enabled"),
    ("mltgnt.media.webchat.push", "validate_delete_body"),
    ("mltgnt.media.webchat.push", "validate_subscription"),
    ("mltgnt.media.webchat.pwa", "manifest"),
    ("mltgnt.media.webchat.pwa", "resolve_pwa_icon"),
    ("mltgnt.media.webchat.pwa", "service_worker_source"),
    ("mltgnt.media.webchat.store", "KINDS"),
    ("mltgnt.media.webchat.store", "MESSAGE_KINDS"),
    ("mltgnt.media.webchat.store", "WebChatStore"),
    ("mltgnt.media.webchat.ui", "INDEX_HTML"),
)


@pytest.mark.parametrize("mod_path,name", _REMOVED_FROM_MODULE_ALL)
def test_removed_names_not_in_module_all(mod_path: str, name: str) -> None:
    mod = importlib.import_module(mod_path)
    assert name not in mod.__all__


_DELETED_NAMES: tuple[tuple[str, str], ...] = (
    ("mltgnt.media._core.cancel", "CancelOutcome"),
    ("mltgnt.media._core.cancel", "find_pending_uids"),
    ("mltgnt.media._core.cancel", "handle_cancel"),
    ("mltgnt.media._core.types", "OutboundMessage"),
    ("mltgnt.media.webchat.store", "KINDS"),
    ("mltgnt.media.webchat.store", "MESSAGE_KINDS"),
)


@pytest.mark.parametrize("mod_path,name", _DELETED_NAMES)
def test_deleted_names_are_gone(mod_path: str, name: str) -> None:
    statement = f"from {mod_path} import {name}"
    with pytest.raises(ImportError):
        exec(compile(statement, "<test>", "exec"), {})


def test_core_client_module_is_removed() -> None:
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("mltgnt.media._core.client")


_KEPT_IN_MODULE_ALL: tuple[tuple[str, str], ...] = (
    ("mltgnt.media._core.hooks", "OnInbound"),
    ("mltgnt.media._core.hooks", "BeforeDispatch"),
    ("mltgnt.media._core.hooks", "AfterPost"),
    ("mltgnt.media._core.hooks", "OnResult"),
    ("mltgnt.media.matrix.client", "MatrixTransport"),
    ("mltgnt.media.matrix.client", "MatrixResponse"),
    ("mltgnt.media.webchat.app", "EventHandler"),
    ("mltgnt.media.hub.guard", "GuardConfig"),
    ("mltgnt.media.hub.server", "HubServerConfig"),
    ("mltgnt.media.hub.server", "serve"),
    ("mltgnt.media.matrix.config", "MatrixMediaConfig"),
    ("mltgnt.media", "id_map"),
    ("mltgnt.media.slack.media_store", "SaveImagesResult"),
    ("mltgnt.media.slack.media_store", "SkippedMedia"),
)


@pytest.mark.parametrize("mod_path,name", _KEPT_IN_MODULE_ALL)
def test_kept_names_stay_in_all(mod_path: str, name: str) -> None:
    mod = importlib.import_module(mod_path)
    assert name in mod.__all__


_HOST_USED_IMPORTS: tuple[tuple[str, str], ...] = tuple(
    ("mltgnt.media", name) for name in MEDIA_PUBLIC_NAMES
) + (
    ("mltgnt.media._core.bridge", "MediaBridge"),
    ("mltgnt.media._core.config", "MediaConfig"),
    ("mltgnt.media._core.hooks", "HookRegistry"),
    ("mltgnt.media._core.thread_reactions", "admit"),
    ("mltgnt.media._core.types", "MediaEvent"),
    ("mltgnt.media.hub.client", "HubClient"),
    ("mltgnt.media.hub.client", "UrllibTransport"),
    ("mltgnt.media.hub.config", "HubMediaConfig"),
    ("mltgnt.media.hub.server", "load_server_config"),
    ("mltgnt.media.hub.subscriber", "HubSubscriber"),
    ("mltgnt.media.slack.app", "build_app"),
    ("mltgnt.media.slack.app", "start_socket_mode"),
    ("mltgnt.media.slack.client", "POST_EXTRA_KEYS"),
    ("mltgnt.media.slack.client", "SlackClient"),
    ("mltgnt.media.slack.client", "UPDATE_EXTRA_KEYS"),
    ("mltgnt.media.slack.client", "split_text"),
    ("mltgnt.media.slack.config", "SlackMediaConfig"),
    ("mltgnt.media.slack.history", "extract_text_from_blocks"),
    ("mltgnt.media.slack.history", "extract_text_from_message"),
    ("mltgnt.media.slack.history", "fetch_thread_messages"),
    ("mltgnt.media.slack.history", "table_block_to_markdown"),
    ("mltgnt.media.slack.inbound", "strip_mentions"),
    ("mltgnt.media.slack.inbound", "thread_ts_from_event"),
    ("mltgnt.media.slack.inbound", "to_media_event"),
    ("mltgnt.media.slack.media_store", "SaveImagesResult"),
    ("mltgnt.media.slack.media_store", "SavedMedia"),
    ("mltgnt.media.slack.media_store", "SkippedMedia"),
    ("mltgnt.media.slack.media_store", "ext_from_mimetype"),
    ("mltgnt.media.slack.media_store", "safe_filename"),
    ("mltgnt.media.slack.media_store", "save_images"),
    ("mltgnt.media.slack.mrkdwn", "markdown_to_mrkdwn"),
    ("mltgnt.media.slack.mrkdwn", "normalize_markdown_residual"),
    ("mltgnt.media.webchat.app", "create_app"),
    ("mltgnt.media.webchat.app", "serve"),
    ("mltgnt.media.webchat.client", "WebChatClient"),
    ("mltgnt.media.webchat.config", "WebChatChannel"),
    ("mltgnt.media.webchat.config", "WebChatMediaConfig"),
    ("mltgnt.media.webchat.config", "WebPushConfig"),
)


@pytest.mark.parametrize("mod_path,name", _HOST_USED_IMPORTS)
def test_host_used_names_are_importable(mod_path: str, name: str) -> None:
    mod = importlib.import_module(mod_path)
    assert getattr(mod, name) is not None
