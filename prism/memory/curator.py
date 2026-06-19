from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta

from prism.core.config import get_settings
from prism.memory.scorer import MemScoreEngine
from prism.memory.store import get_memory_store
from prism.models.enums import MemoryType
from prism.models.schemas import CurationReport, MemoryEvent, MemScore

logger = logging.getLogger(__name__)

CURATOR_HARD_LIMITS = {
    "max_deletions_per_cycle": 0.20,
    "protected_score_threshold": 0.80,
    "failure_memories_protected": True,
    "min_memories_per_type": 3,
}


class MemoryCuratorAgent:
    """Keeps the memory store healthy. Runs on CLEAN path for MVP."""

    CYCLE_ORDER = [
        "expire_temporal",
        "merge_duplicates",
        "compress_episodics",
        "apply_decay",
        "archive_weak",
        "promote_hot",
        "resolve_contradictions",
    ]

    def __init__(self) -> None:
        self.store = get_memory_store()
        self.scorer = MemScoreEngine()
        self.settings = get_settings()

    async def run_cycle(
        self,
        session_id: str,
        operations: list[str] | None = None,
    ) -> CurationReport:
        ops = operations or self.CYCLE_ORDER
        report = CurationReport()
        all_memories = await self.store.list_all()
        report.memory_count_before = len(all_memories)
        if all_memories:
            report.avg_score_before = sum(m.mem_score.total for m in all_memories) / len(all_memories)

        for op in ops:
            if op == "expire_temporal":
                report.operations["expire_temporal"] = await self.expire_temporal()
            elif op == "merge_duplicates":
                merged = await self.merge_duplicates()
                report.merged += merged
                report.operations["merge_duplicates"] = merged
            elif op == "compress_episodics":
                compressed = await self.compress_episodics()
                report.compressed += compressed
                report.operations["compress_episodics"] = compressed
            elif op == "apply_decay":
                report.operations["apply_decay"] = await self.apply_decay()
            elif op == "archive_weak":
                archived, pending = await self.archive_weak()
                report.archived += archived
                report.pending_human_approval += pending
                report.operations["archive_weak"] = {"archived": archived, "pending": pending}
            elif op == "promote_hot":
                promoted = await self.promote_hot()
                report.promoted_to_fast_index += promoted
                report.operations["promote_hot"] = promoted
            elif op == "resolve_contradictions":
                report.operations["resolve_contradictions"] = await self.resolve_contradictions()

        remaining = await self.store.list_all()
        report.memory_count_after = len(remaining)
        if remaining:
            report.avg_score_after = sum(m.mem_score.total for m in remaining) / len(remaining)
        return report

    async def expire_temporal(self) -> int:
        now = datetime.utcnow()
        count = 0
        for mem in await self.store.list_all():
            if mem.memory_type == MemoryType.TEMPORAL and mem.expires_at and mem.expires_at < now:
                await self.store.vector.upsert(mem.model_copy(update={"archived": True}))
                count += 1
        return count

    async def merge_duplicates(self, threshold: float = 0.92) -> int:
        memories = await self.store.list_all()
        merged = 0
        seen: set[str] = set()
        for i, a in enumerate(memories):
            if a.id in seen or a.archived:
                continue
            for b in memories[i + 1 :]:
                if b.id in seen or b.archived:
                    continue
                if self._similarity(a.content, b.content) > threshold:
                    canonical = a if a.mem_score.total >= b.mem_score.total else b
                    other = b if canonical.id == a.id else a
                    seen.add(other.id)
                    await self.store.vector.upsert(other.model_copy(update={"archived": True}))
                    await self.store.graph.add_edge(canonical.id, "MERGED_FROM", other.id)
                    merged += 1
        return merged

    async def compress_episodics(self, days: int = 14) -> int:
        cutoff = datetime.utcnow() - timedelta(days=days)
        episodics = [
            m
            for m in await self.store.list_all()
            if m.memory_type == MemoryType.EPISODIC
            and m.created_at < cutoff
            and not m.archived
        ]
        if len(episodics) < 2:
            return 0
        summary_content = " | ".join(e.content[:100] for e in episodics[:10])
        summary = MemoryEvent(
            id=f"mem_{uuid.uuid4().hex[:12]}",
            session_id="curator",
            content=f"Compressed episodic summary: {summary_content}",
            memory_type=MemoryType.SEMANTIC,
            mem_score=MemScore(
                confidence=sum(e.mem_score.confidence for e in episodics) / len(episodics),
                usefulness=max(e.mem_score.usefulness for e in episodics),
            ),
            derived_from=[e.id for e in episodics[:10]],
            embedding=self.store.gateway.embed([summary_content])[0],
        )
        await self.store.upsert(summary)
        for e in episodics[:10]:
            await self.store.vector.upsert(e.model_copy(update={"archived": True}))
        return 1

    async def apply_decay(self) -> int:
        count = 0
        now = datetime.utcnow()
        for mem in await self.store.list_all():
            if mem.memory_type == MemoryType.FAILURE:
                continue
            new_score = self.scorer.apply_daily_decay(mem.mem_score, mem.memory_type, now)
            await self.store.vector.upsert(mem.model_copy(update={"mem_score": new_score}))
            count += 1
        return count

    async def archive_weak(self, threshold: float = 0.15) -> tuple[int, int]:
        memories = await self.store.list_all()
        max_delete = int(len(memories) * CURATOR_HARD_LIMITS["max_deletions_per_cycle"])
        auto_archive: list[MemoryEvent] = []
        needs_approval: list[MemoryEvent] = []

        for mem in memories:
            if mem.never_delete or mem.memory_type == MemoryType.FAILURE:
                continue
            if mem.mem_score.total > threshold:
                continue
            if mem.mem_score.total > CURATOR_HARD_LIMITS["protected_score_threshold"]:
                needs_approval.append(mem)
            else:
                auto_archive.append(mem)

        auto_archive = auto_archive[:max_delete]
        for mem in auto_archive:
            await self.store.vector.upsert(mem.model_copy(update={"archived": True}))
        return len(auto_archive), len(needs_approval)

    async def promote_hot(self, threshold: float = 0.85) -> int:
        count = 0
        for mem in await self.store.list_all():
            if mem.memory_type == MemoryType.PROCEDURAL and mem.mem_score.usefulness >= threshold:
                count += 1
        return count

    async def resolve_contradictions(self) -> int:
        return sum(1 for m in await self.store.list_all() if m.contradiction_flag)

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        set_a = set(a.lower().split())
        set_b = set(b.lower().split())
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)
