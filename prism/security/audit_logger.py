from __future__ import annotations

import asyncio
import logging

from prism.core.config import get_settings
from prism.storage.audit_table import AuditEvent

logger = logging.getLogger(__name__)


class AuditLogger:
    """Append-only immutable audit log for memory write operations."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._by_memory: dict[str, list[AuditEvent]] = {}

    async def log(
        self,
        operation: str,
        memory_id: str | None = None,
        source_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        triggered_by: str = "system",
        previous_trust: float | None = None,
        new_trust: float | None = None,
        reason: str | None = None,
    ) -> AuditEvent:
        settings = get_settings()
        if not settings.prism_audit_log_enabled:
            return AuditEvent(operation=operation)

        event = AuditEvent(
            operation=operation,
            memory_id=memory_id,
            source_id=source_id,
            agent_id=agent_id,
            session_id=session_id,
            triggered_by=triggered_by,
            previous_trust=previous_trust,
            new_trust=new_trust,
            reason=reason,
        )
        await self._append(event)
        return event

    async def _append(self, event: AuditEvent) -> None:
        self._events.append(event)
        if event.memory_id:
            self._by_memory.setdefault(event.memory_id, []).append(event)
        logger.debug("Audit: %s memory=%s", event.operation, event.memory_id)

    def get_events_for_memory(self, memory_id: str) -> list[AuditEvent]:
        return list(self._by_memory.get(memory_id, []))

    def all_events(self) -> list[AuditEvent]:
        return list(self._events)


_audit_logger: AuditLogger | None = None


def get_audit_logger() -> AuditLogger:
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger
