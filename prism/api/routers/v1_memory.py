from __future__ import annotations

from fastapi import APIRouter

from prism.memory.domain_trust_resolver import DomainTrustResolver
from prism.memory.store import get_memory_store
from prism.memory.trust_propagator import TrustPropagator
from prism.models.enums import MemoryType
from prism.storage.vector_store import RetrievalFilter

router = APIRouter(prefix="/v1/memory", tags=["v1-memory"])


@router.post("/remember")
async def remember(body: dict):
    store = get_memory_store()
    domain = body.get("domain")
    source_url = body.get("source_url", "manual")
    trust = DomainTrustResolver(domain=domain).get_trust(source_url) if source_url else 0.70

    mem = await store.store_manual(
        content=body["content"],
        memory_type=MemoryType(body.get("memory_type", "SEMANTIC")),
        session_id=body.get("agent_id", "external"),
        source=source_url,
        initial_confidence=trust,
        agent_id=body.get("agent_id"),
        triggered_by="v1_remember",
    )
    return {
        "memory_id": mem.id,
        "mem_score": mem.mem_score.total,
        "source_trust": mem.source_trust,
    }


@router.post("/recall")
async def recall(body: dict):
    store = get_memory_store()
    filters = RetrievalFilter(
        min_source_trust=body.get("min_trust", 0.30),
        limit=body.get("top_k", 5),
    )
    memories = await store.search(body["query"], filters)
    memories = sorted(memories, key=lambda m: m.mem_score.total, reverse=True)
    return {
        "memories": [
            {
                "memory_id": m.id,
                "content": m.content,
                "mem_score": m.mem_score.total,
                "source_trust": m.effective_trust,
                "memory_type": m.memory_type.value,
            }
            for m in memories[: body.get("top_k", 5)]
        ]
    }


@router.post("/forget")
async def forget(body: dict):
    store = get_memory_store()
    source_id = body["source_id"]
    previous = await store.sql.get_source_trust(source_id)
    new_trust = await store.update_source_trust(
        source_id,
        penalty=0.50,
        agent_id=body.get("agent_id"),
        session_id=body.get("agent_id"),
        triggered_by="v1_forget",
        reason=body.get("reason", "External forget request"),
    )
    trust_drop = previous - new_trust
    propagated = await TrustPropagator().propagate(source_id, trust_drop, store)
    return {"penalised": True, "new_trust": new_trust, "propagated_to": propagated}


@router.get("/health")
async def v1_health():
    store = get_memory_store()
    all_mem = await store.list_all()
    banned = await store.sql.list_penalised_sources()
    return {
        "status": "ok",
        "total_memories": len(all_mem),
        "banned_sources": len(banned),
    }
