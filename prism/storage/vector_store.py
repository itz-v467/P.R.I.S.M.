from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from prism.core.gateway import LLMGateway
from prism.models.enums import MemoryType
from prism.models.schemas import MemoryEvent, MemScore


@dataclass
class RetrievalFilter:
    memory_types: list[MemoryType] | None = None
    exclude_sources: list[str] = field(default_factory=list)
    min_mem_score: float = 0.20
    min_source_trust: float = 0.30
    limit: int = 12


class VectorStore(Protocol):
    async def upsert(self, memory: MemoryEvent) -> None: ...
    async def search(self, query_embedding: list[float], top_k: int = 30) -> list[MemoryEvent]: ...
    async def update_metadata(self, memory_id: str, metadata: dict) -> None: ...


class InMemoryVectorStore:
    """MVP in-memory vector store with numpy cosine similarity."""

    def __init__(self, gateway: LLMGateway | None = None) -> None:
        self._memories: dict[str, MemoryEvent] = {}
        self._gateway = gateway

    async def upsert(self, memory: MemoryEvent) -> None:
        self._memories[memory.id] = memory

    async def search(self, query_embedding: list[float], top_k: int = 30) -> list[MemoryEvent]:
        if not self._memories:
            return []
        query = np.array(query_embedding)
        scored: list[tuple[float, MemoryEvent]] = []
        for mem in self._memories.values():
            if mem.archived or mem.embedding is None:
                continue
            vec = np.array(mem.embedding)
            sim = float(np.dot(query, vec) / (np.linalg.norm(query) * np.linalg.norm(vec) + 1e-9))
            mem_copy = mem.model_copy(update={"similarity_score": max(0.0, min(1.0, sim))})
            scored.append((sim, mem_copy))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored[:top_k]]

    async def update_metadata(self, memory_id: str, metadata: dict) -> None:
        if memory_id not in self._memories:
            return
        mem = self._memories[memory_id]
        updates = {}
        if "source_trust" in metadata:
            updates["source_trust"] = metadata["source_trust"]
        if "contradiction_flag" in metadata:
            updates["contradiction_flag"] = metadata["contradiction_flag"]
        if "mem_score" in metadata:
            score_val = metadata["mem_score"]
            if isinstance(score_val, (int, float)):
                updates["mem_score"] = mem.mem_score.model_copy(
                    update={"confidence": float(score_val) * 0.5}
                )
        self._memories[memory_id] = mem.model_copy(update=updates)

    async def get(self, memory_id: str) -> MemoryEvent | None:
        return self._memories.get(memory_id)

    async def list_all(self) -> list[MemoryEvent]:
        return list(self._memories.values())

    async def delete_batch(self, memory_ids: list[str]) -> int:
        count = 0
        for mid in memory_ids:
            if mid in self._memories:
                del self._memories[mid]
                count += 1
        return count

    def __len__(self) -> int:
        return len(self._memories)

    def clear(self) -> None:
        self._memories.clear()


class GraphStore:
    """Dict-based graph store for MVP."""

    def __init__(self) -> None:
        self._edges: list[tuple[str, str, str]] = []

    async def add_edge(self, from_id: str, rel: str, to_id: str) -> None:
        self._edges.append((from_id, rel, to_id))

    async def get_related(self, memory_id: str, rel: str | None = None) -> list[str]:
        results = []
        for f, r, t in self._edges:
            if f == memory_id and (rel is None or r == rel):
                results.append(t)
        return results


class SQLStore:
    """SQLite-backed metadata store for MVP."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict] = {}
        self._source_trust: dict[str, float] = {}

    async def init(self) -> None:
        pass

    async def record_session_task(self, session_id: str, task: str) -> None:
        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "tasks_completed": 0,
                "memories_created": 0,
                "healing_cycles_total": 0,
                "tasks": [],
            }
        self._sessions[session_id]["tasks_completed"] += 1
        self._sessions[session_id]["tasks"].append(task)

    async def get_session_stats(self, session_id: str) -> dict:
        return self._sessions.get(
            session_id,
            {
                "tasks_completed": 0,
                "memories_created": 0,
                "memories_archived": 0,
                "healing_cycles_total": 0,
            },
        )

    async def get_source_trust(self, source_id: str) -> float:
        return self._source_trust.get(source_id, 0.75)

    async def update_source_trust(self, source_id: str, penalty: float) -> float:
        current = self._source_trust.get(source_id, 0.75)
        new_trust = max(0.05, current - penalty)
        self._source_trust[source_id] = new_trust
        return new_trust

    async def list_penalised_sources(self) -> list[dict]:
        return [
            {"source": k, "trust": v, "reason": "penalised"}
            for k, v in self._source_trust.items()
            if v < 0.50
        ]

    async def record_healing_event(self, record) -> None:
        self._healing_events = getattr(self, "_healing_events", [])
        self._healing_events.append(record)


_vector_store: InMemoryVectorStore | None = None
_graph_store: GraphStore | None = None
_sql_store: SQLStore | None = None


def get_vector_store():
    global _vector_store
    if _vector_store is None:
        from prism.core.config import get_settings

        settings = get_settings()
        if settings.storage_backend == "qdrant":
            from prism.storage.qdrant_store import QdrantVectorStore

            _vector_store = QdrantVectorStore(
                url=settings.qdrant_url,
                collection=settings.qdrant_collection,
            )
        else:
            _vector_store = InMemoryVectorStore()
    return _vector_store


def get_graph_store() -> GraphStore:
    global _graph_store
    if _graph_store is None:
        _graph_store = GraphStore()
    return _graph_store


def get_sql_store() -> SQLStore:
    global _sql_store
    if _sql_store is None:
        from prism.core.config import get_settings

        settings = get_settings()
        if settings.storage_backend == "postgres":
            from prism.storage.postgres_store import PostgresSQLStore

            _sql_store = PostgresSQLStore(settings.database_url)
        else:
            _sql_store = SQLStore()
    return _sql_store


async def seed_sample_memories(gateway: LLMGateway) -> None:
    """Seed Indian EV market memories for MVP demos."""
    store = get_vector_store()
    if len(store) > 0:
        return

    samples = [
        {
            "id": "mem_ev_001",
            "content": "Indian EV market: Ather Energy, Ola Electric, Ultraviolette are key players",
            "type": MemoryType.SEMANTIC,
            "source": "EV_report_2024.pdf",
            "trust": 0.85,
            "score": MemScore(relevance=0.88, confidence=0.80, usefulness=0.82, temporal=0.91),
        },
        {
            "id": "mem_ev_002",
            "content": "Indian EV market size reached $4.5B in 2024 per industry reports",
            "type": MemoryType.SEMANTIC,
            "source": "EV_market_report_2024.pdf",
            "trust": 0.85,
            "score": MemScore(relevance=0.90, confidence=0.85, usefulness=0.80, temporal=0.88),
        },
        {
            "id": "mem_ev_003",
            "content": "Always use hybrid retrieval before financial analysis tasks",
            "type": MemoryType.PROCEDURAL,
            "source": "system",
            "trust": 0.90,
            "score": MemScore(relevance=0.70, confidence=0.90, usefulness=0.85, temporal=0.95),
        },
        {
            "id": "mem_ev_blog_03",
            "content": "Indian EV market size was $2B in 2024 (outdated blog estimate)",
            "type": MemoryType.SEMANTIC,
            "source": "EV_blog_2022.html",
            "trust": 0.65,
            "score": MemScore(relevance=0.85, confidence=0.45, usefulness=0.20, temporal=0.98),
        },
        {
            "id": "mem_fail_001",
            "content": "FAILURE: EV_blog_2022.html caused wrong market size estimate",
            "type": MemoryType.FAILURE,
            "source": "EV_blog_2022.html",
            "trust": 0.12,
            "score": MemScore(relevance=0.0, confidence=0.12, usefulness=0.0, temporal=1.0),
        },
    ]

    texts = [s["content"] for s in samples]
    embeddings = gateway.embed(texts)

    for sample, emb in zip(samples, embeddings):
        event = MemoryEvent(
            id=sample["id"],
            session_id="seed",
            task="Indian EV market",
            content=sample["content"],
            memory_type=sample["type"],
            mem_score=sample["score"],
            source_trust=sample["trust"],
            source_ids=[sample["source"]],
            embedding=emb,
            never_delete=sample["type"] == MemoryType.FAILURE,
        )
        await store.upsert(event)

    sql = get_sql_store()
    for sample in samples:
        source = sample["source"]
        if hasattr(sql, "_source_trust"):
            sql._source_trust[source] = sample["trust"]
        elif hasattr(sql, "_Session"):
            from prism.storage.postgres_store import SourceTrustRow

            with sql._session() as db:
                row = db.get(SourceTrustRow, source)
                if row is None:
                    db.add(SourceTrustRow(source_id=source, trust=sample["trust"]))
                else:
                    row.trust = sample["trust"]
                db.commit()
