from __future__ import annotations

import asyncio
from datetime import datetime

from prism.metrics.models import HealingEventRecord
from prism.models.schemas import PRISMState
from prism.storage.vector_store import get_sql_store


class HealingMetricsTracker:
    """Records healing events and computes session-over-session improvement."""

    def __init__(self) -> None:
        self._memory_events: dict[str, list[HealingEventRecord]] = {}

    async def record(self, state: PRISMState, agent_id: str | None = None) -> None:
        agent = agent_id or state.agent_id or "default_agent"
        healed = list(state.heal_context.penalised_sources if state.heal_context else [])
        if state.reflection_audit:
            healed.extend(state.reflection_audit.affected_source_ids)
        healed = list(dict.fromkeys(healed))

        session_num = len(self._memory_events.get(agent, [])) + 1
        record = HealingEventRecord(
            agent_id=agent,
            session_id=state.session_id,
            session_num=session_num,
            heal_count=state.heal_count,
            healed_sources=healed,
        )

        await self._persist(record)

    async def _persist(self, record: HealingEventRecord) -> None:
        self._memory_events.setdefault(record.agent_id, []).append(record)
        sql = get_sql_store()
        if hasattr(sql, "record_healing_event"):
            await sql.record_healing_event(record)

    def get_metrics(self, agent_id: str) -> dict:
        events = self._memory_events.get(agent_id, [])
        if not events:
            return {
                "agent_id": agent_id,
                "total_sessions": 0,
                "healing_curve": [],
                "improvement_percent": 0.0,
                "permanently_banned_sources": [],
                "status": "LEARNING",
            }

        curve = [
            {
                "session": e.session_num,
                "heal_count": e.heal_count,
                "date": e.timestamp.strftime("%Y-%m-%d"),
            }
            for e in events
        ]
        first_heal = events[0].heal_count
        last_heal = events[-1].heal_count
        improvement = (
            ((first_heal - last_heal) / first_heal * 100.0) if first_heal > 0 else 100.0
        )

        banned: set[str] = set()
        for e in events:
            banned.update(e.healed_sources)

        status = self._compute_status(events)

        return {
            "agent_id": agent_id,
            "total_sessions": len(events),
            "healing_curve": curve,
            "improvement_percent": round(improvement, 1),
            "permanently_banned_sources": sorted(banned),
            "status": status,
        }

    def _compute_status(self, events: list[HealingEventRecord]) -> str:
        if len(events) < 5:
            return "LEARNING"
        last_three = [e.heal_count for e in events[-3:]]
        if all(h == 0 for h in last_three):
            return "CONVERGED"
        counts = [e.heal_count for e in events]
        if len(counts) >= 2 and counts[-1] < counts[0]:
            return "IMPROVING"
        return "LEARNING"


_tracker: HealingMetricsTracker | None = None


def get_healing_tracker() -> HealingMetricsTracker:
    global _tracker
    if _tracker is None:
        _tracker = HealingMetricsTracker()
    return _tracker
