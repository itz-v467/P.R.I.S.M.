from __future__ import annotations

import uuid
from typing import Protocol

from prism.core.client import get_gateway
from prism.memory.domain_trust_resolver import DomainTrustResolver
from prism.memory.trust_propagator import TrustPropagator
from prism.models.enums import MemoryType
from prism.models.schemas import MemoryEvent, MemScore
from prism.security.audit_logger import get_audit_logger
from prism.security.sanitiser import MemorySanitiser
from prism.storage.vector_store import RetrievalFilter, get_graph_store, get_sql_store, get_vector_store


class MemoryStore(Protocol):
    async def upsert(self, memory: MemoryEvent) -> None: ...
    async def search(self, query: str, filters: RetrievalFilter | None = None) -> list[MemoryEvent]: ...
    async def get(self, memory_id: str) -> MemoryEvent | None: ...
    async def update_source_trust(self, source_id: str, penalty: float, **kwargs) -> float: ...


class UnifiedMemoryStore:
    """Unified memory store coordinating vector + SQL + graph backends."""

    def __init__(self) -> None:
        self.vector = get_vector_store()
        self.sql = get_sql_store()
        self.graph = get_graph_store()
        self.gateway = get_gateway()
        self.sanitiser = MemorySanitiser()
        self.audit = get_audit_logger()
        self.domain_resolver = DomainTrustResolver()
        self.propagator = TrustPropagator()

    async def upsert(
        self,
        memory: MemoryEvent,
        *,
        skip_audit: bool = False,
        triggered_by: str = "store",
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        if memory.embedding is None:
            memory = memory.model_copy(
                update={"embedding": self.gateway.embed([memory.content])[0]}
            )
        await self.vector.upsert(memory)
        for parent_id in memory.derived_from:
            await self.graph.add_edge(memory.id, "DERIVED_FROM", parent_id)

        if not skip_audit:
            await self.audit.log(
                operation="STORE",
                memory_id=memory.id,
                source_id=memory.source_ids[0] if memory.source_ids else None,
                agent_id=agent_id,
                session_id=session_id,
                triggered_by=triggered_by,
                new_trust=memory.source_trust,
            )

    async def get(self, memory_id: str) -> MemoryEvent | None:
        return await self.vector.get(memory_id)

    async def search(self, query: str, filters: RetrievalFilter | None = None) -> list[MemoryEvent]:
        filters = filters or RetrievalFilter()
        embedding = self.gateway.embed([query])[0]
        candidates = await self.vector.search(embedding, top_k=filters.limit * 3)

        results = []
        for mem in candidates:
            if filters.memory_types and mem.memory_type not in filters.memory_types:
                continue
            if any(src in filters.exclude_sources for src in mem.source_ids):
                continue
            if mem.effective_trust < filters.min_source_trust:
                continue
            if mem.mem_score.total < filters.min_mem_score:
                continue
            if mem.contradiction_flag and mem.memory_type != MemoryType.FAILURE:
                continue
            results.append(mem)
        return results[: filters.limit]

    async def update_source_trust(
        self,
        source_id: str,
        penalty: float,
        *,
        agent_id: str | None = None,
        session_id: str | None = None,
        triggered_by: str = "trust_evaluator",
        reason: str | None = None,
    ) -> float:
        previous = await self.sql.get_source_trust(source_id)
        new_trust = await self.sql.update_source_trust(source_id, penalty)
        trust_drop = previous - new_trust

        for mem in await self.vector.list_all():
            if source_id in mem.source_ids:
                updated_score = mem.mem_score.model_copy(
                    update={"confidence": max(0.0, mem.mem_score.confidence - penalty)}
                )
                updated = mem.model_copy(
                    update={
                        "source_trust": new_trust,
                        "mem_score": updated_score,
                        "contradiction_flag": True,
                    }
                )
                await self.vector.upsert(updated)
                await self.vector.update_metadata(mem.id, {
                    "source_trust": new_trust,
                    "contradiction_flag": True,
                    "mem_score": updated_score.total,
                })
                await self.audit.log(
                    operation="PENALISE",
                    memory_id=mem.id,
                    source_id=source_id,
                    agent_id=agent_id,
                    session_id=session_id,
                    triggered_by=triggered_by,
                    previous_trust=previous,
                    new_trust=new_trust,
                    reason=reason,
                )

        if trust_drop >= 0.20:
            await self.propagator.propagate(source_id, trust_drop, self)

        return new_trust

    async def store_manual(
        self,
        content: str,
        memory_type: MemoryType,
        session_id: str,
        source: str = "manual",
        initial_confidence: float | None = None,
        domain: str | None = None,
        agent_id: str | None = None,
        triggered_by: str = "manual",
        cites: list[str] | None = None,
    ) -> MemoryEvent:
        cleaned = self.sanitiser.clean(content)
        if initial_confidence is None:
            resolver = DomainTrustResolver(domain=domain) if domain else self.domain_resolver
            initial_confidence = resolver.get_trust(source)

        mem = MemoryEvent(
            id=f"mem_{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            task="",
            content=cleaned,
            memory_type=memory_type,
            mem_score=MemScore(confidence=initial_confidence, relevance=0.5, usefulness=0.5),
            source_trust=initial_confidence,
            source_ids=[source],
            cites=cites or [],
            embedding=self.gateway.embed([cleaned])[0],
        )
        await self.upsert(
            mem,
            triggered_by=triggered_by,
            agent_id=agent_id,
            session_id=session_id,
        )
        return mem

    async def list_all(self) -> list[MemoryEvent]:
        return await self.vector.list_all()


_store: UnifiedMemoryStore | None = None


def get_memory_store() -> UnifiedMemoryStore:
    global _store
    if _store is None:
        _store = UnifiedMemoryStore()
    return _store
