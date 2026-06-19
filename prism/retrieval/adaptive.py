from __future__ import annotations

import logging

from prism.core.config import get_settings
from prism.memory.scorer import MemScoreEngine
from prism.security.readonly_store import ReadOnlyMemoryStore
from prism.memory.store import UnifiedMemoryStore, get_memory_store
from prism.models.enums import MemoryType
from prism.models.schemas import HealContext, MemoryEvent, MemScore, PlannerOutput
from prism.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from prism.retrieval.reranker import rerank_by_memscore
from prism.retrieval.web_search import get_web_search_provider
from prism.storage.vector_store import RetrievalFilter, get_vector_store

logger = logging.getLogger(__name__)


class AdaptiveRetrievalEngine:
    """Trust-weighted adaptive retrieval per BUSINESS_LOGIC.md Layer 4."""

    def __init__(self, store: UnifiedMemoryStore | None = None) -> None:
        base = store or get_memory_store()
        self._write_store = base
        self.store = ReadOnlyMemoryStore(base)
        self.scorer = MemScoreEngine()
        self.hybrid = HybridRetriever()
        self.settings = get_settings()

    async def retrieve(
        self,
        task: str,
        planner_output: PlannerOutput,
        heal_context: HealContext | None = None,
        top_k: int = 12,
    ) -> list[MemoryEvent]:
        heal_context = heal_context or HealContext()
        memory_types = None
        if planner_output.memory_types_needed:
            memory_types = [
                MemoryType(t) for t in planner_output.memory_types_needed if t in MemoryType.__members__
            ]

        filters = RetrievalFilter(
            memory_types=memory_types,
            exclude_sources=heal_context.penalised_sources,
            min_mem_score=self.settings.min_score_threshold,
            min_source_trust=self.settings.min_trust_threshold,
            limit=top_k * 3,
        )

        vector = get_vector_store()
        all_memories = await vector.list_all()
        self.hybrid.rebuild_index(all_memories)

        embedding = self.store.gateway.embed([task])[0]
        dense = await vector.search(embedding, top_k=30)
        sparse = self.hybrid.bm25_search(task, top_k=30)
        fused = reciprocal_rank_fusion(dense, sparse, top_k=30)

        filtered = []
        for mem in fused:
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
            filtered.append(mem)

        ranked = rerank_by_memscore(filtered, self.scorer)
        result = ranked[:top_k]

        if not self._is_sufficient(result):
            result = await self._web_fallback(task, result, top_k)

        return result

    async def _web_fallback(
        self, task: str, memories: list[MemoryEvent], top_k: int
    ) -> list[MemoryEvent]:
        if not self.settings.enable_web_fallback:
            logger.warning("Retrieval sufficiency below threshold — enable_web_fallback=false")
            return memories

        provider = get_web_search_provider()
        snippets = await provider.search(task)
        if not snippets:
            return memories

        from uuid import uuid4

        gateway = self._write_store.gateway
        for snippet in snippets[:3]:
            emb = gateway.embed([snippet])[0]
            web_mem = MemoryEvent(
                id=f"mem_web_{uuid4().hex[:8]}",
                session_id="web_fallback",
                task=task,
                content=snippet,
                memory_type=MemoryType.SEMANTIC,
                mem_score=MemScore(confidence=0.50, relevance=0.60, usefulness=0.40),
                source_trust=0.50,
                source_ids=["web_search"],
                embedding=emb,
            )
            await self._write_store.upsert(web_mem, triggered_by="web_fallback")
            memories.append(web_mem)

        return rerank_by_memscore(memories, self.scorer)[:top_k]

    def _is_sufficient(self, memories: list[MemoryEvent]) -> bool:
        if not memories:
            return False
        avg_confidence = sum(m.mem_score.confidence for m in memories) / len(memories)
        return avg_confidence >= self.settings.sufficiency_threshold
