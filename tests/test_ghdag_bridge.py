"""tests/test_ghdag_bridge.py — ghdag_bridge non-consolidated + integrated testing.

Coverage:
  - _scheduler_audit_context(): request_id propagation
"""
from __future__ import annotations

from mltgnt.bridges.ghdag_bridge import _scheduler_audit_context


# ---------------------------------------------------------------------------
# request_id — AuditContext Propagation#1346)
# ---------------------------------------------------------------------------


class TestRequestIdPropagation:
    def test_scheduler_audit_context_with_request_id(self):
        """_scheduler_audit_context passes request_id to AuditContext."""
        ctx = _scheduler_audit_context(None, None, request_id="test-rid")
        assert ctx.source == "mltgnt-scheduler"
        assert ctx.request_id == "test-rid"
