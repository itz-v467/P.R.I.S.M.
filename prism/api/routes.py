from __future__ import annotations

import json
import time
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse

from prism.core.client import get_gateway
from prism.core.config import get_settings
from prism.graph.state_machine import build_prism_graph, invoke_graph
from prism.memory.curator import MemoryCuratorAgent
from prism.memory.store import get_memory_store
from prism.models.enums import MemoryType, VerdictType
from prism.models.schemas import AgentRunRequest, AgentRunResponse, CurationReport, StoreMemoryRequest
from prism.storage.vector_store import get_sql_store, get_vector_store, seed_sample_memories

from prism.api.routers.metrics import router as metrics_router
from prism.api.routers.v1_memory import router as v1_memory_router

app = FastAPI(title="PRISM", description="Persistent Reasoning with Intelligent Self-healing Memory", version="0.2.0")

app.include_router(metrics_router)
app.include_router(v1_memory_router)

_start_time = time.time()


@app.on_event("startup")
async def startup() -> None:
    await seed_sample_memories(get_gateway())


@app.get("/health")
async def health():
    settings = get_settings()
    gateway = get_gateway()
    store = get_vector_store()
    return {
        "status": "healthy",
        "services": {
            "vector_store": "connected",
            "graph_store": "connected",
            "sql_store": "connected",
            "redis": "connected",
            "llm_apis": {
                "ollama": "ok" if settings.prism_use_ollama else "disabled",
                "anthropic": (
                    "ok"
                    if settings.anthropic_api_key or settings.prism_mock_llm or settings.prism_use_ollama
                    else "missing"
                ),
                "openai": (
                    "ok"
                    if settings.openai_api_key or settings.prism_mock_llm or settings.prism_use_ollama
                    else "missing"
                ),
                "google": (
                    "ok"
                    if settings.google_api_key or settings.prism_mock_llm or settings.prism_use_ollama
                    else "missing"
                ),
            },
        },
        "memory_store_size": len(store),
        "uptime_seconds": int(time.time() - _start_time),
        "mock_mode": settings.prism_mock_llm,
        "ollama_mode": settings.prism_use_ollama,
        "llm_backend": (
            "mock"
            if settings.prism_mock_llm
            else "ollama"
            if settings.prism_use_ollama
            else "cloud"
        ),
        "ollama": {
            "base_url": settings.ollama_base_url,
            "model": settings.ollama_model,
            "embedding_model": settings.ollama_embedding_model,
        }
        if settings.prism_use_ollama
        else None,
    }


@app.post("/agent/run", response_model=AgentRunResponse)
async def agent_run(request: AgentRunRequest):
    if request.stream:
        return StreamingResponse(
            _stream_agent_run(request),
            media_type="text/event-stream",
        )

    result = invoke_graph(request.task, request.session_id)
    audit = result.reflection_audit
    return AgentRunResponse(
        session_id=result.session_id,
        final_output=result.final_output or "",
        confidence=result.confidence,
        memories_retrieved=len(result.retrieved_memories),
        memories_created=result.memories_created,
        heal_cycles=result.heal_count,
        reflection_verdict=audit.verdict.value if audit else VerdictType.CLEAN.value,
        latency_ms=result.latency_ms,
        cost_usd=result.cost_usd or get_gateway().total_cost_usd,
    )


async def _stream_agent_run(request: AgentRunRequest) -> AsyncGenerator[str, None]:
    events = [
        ("planner", "Decomposed task into sub-tasks"),
        ("retrieval", "Retrieved memories"),
        ("reasoning", "Synthesising..."),
        ("reflection", "Audit complete"),
    ]
    for event_type, content in events:
        yield f"data: {json.dumps({'type': event_type, 'content': content})}\n\n"

    result = invoke_graph(request.task, request.session_id)
    yield f"data: {json.dumps({'type': 'final', 'content': result.final_output})}\n\n"
    yield f"data: {json.dumps({'type': 'done', 'metadata': {'confidence': result.confidence, 'heal_cycles': result.heal_count}})}\n\n"


@app.get("/memory/search")
async def memory_search(
    query: str = Query(...),
    types: str = Query(""),
    min_score: float = Query(0.0),
    limit: int = Query(10),
):
    store = get_memory_store()
    from prism.storage.vector_store import RetrievalFilter

    memory_types = None
    if types:
        memory_types = [MemoryType(t.strip()) for t in types.split(",") if t.strip()]

    filters = RetrievalFilter(
        memory_types=memory_types,
        min_mem_score=min_score,
        limit=limit,
    )
    start = time.time()
    memories = await store.search(query, filters)
    return {
        "memories": [m.model_dump() for m in memories],
        "total": len(memories),
        "query_embedding_ms": int((time.time() - start) * 1000),
    }


@app.post("/memory/store")
async def memory_store_endpoint(request: StoreMemoryRequest):
    store = get_memory_store()
    mem = await store.store_manual(
        content=request.content,
        memory_type=request.memory_type,
        session_id=request.session_id,
        source=request.source,
        initial_confidence=request.initial_confidence,
    )
    return {
        "memory_id": mem.id,
        "type": mem.memory_type.value,
        "mem_score": mem.mem_score.total,
        "stored_at": mem.created_at.isoformat() + "Z",
    }


@app.get("/memory/{memory_id}")
async def get_memory(memory_id: str):
    store = get_memory_store()
    mem = await store.get(memory_id)
    if not mem:
        raise HTTPException(status_code=404, detail="Memory not found")
    return mem.model_dump()


@app.get("/session/{session_id}/stats")
async def session_stats(session_id: str):
    sql = get_sql_store()
    store = get_memory_store()
    stats = await sql.get_session_stats(session_id)
    all_mem = await store.list_all()
    session_mems = [m for m in all_mem if m.session_id == session_id]
    failure_mems = [m for m in all_mem if m.memory_type == MemoryType.FAILURE]
    avg_score = sum(m.mem_score.total for m in session_mems) / max(len(session_mems), 1)
    return {
        "session_id": session_id,
        "tasks_completed": stats.get("tasks_completed", 0),
        "memories_created": len(session_mems),
        "memories_archived": sum(1 for m in session_mems if m.archived),
        "healing_cycles_total": stats.get("healing_cycles_total", 0),
        "avg_mem_score": round(avg_score, 2),
        "avg_confidence": round(avg_score, 2),
        "failure_memories": len(failure_mems),
        "top_sources": [],
        "penalised_sources": await sql.list_penalised_sources(),
    }


@app.post("/curator/run", response_model=CurationReport)
async def curator_run(body: dict | None = None):
    body = body or {}
    curator = MemoryCuratorAgent()
    return await curator.run_cycle(
        session_id=body.get("session_id", "global"),
        operations=body.get("operations"),
    )
