from __future__ import annotations

import logging

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams

from prism.models.schemas import MemoryEvent

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Production vector store backed by Qdrant."""

    def __init__(self, url: str, collection: str = "prism_memories", dim: int = 128) -> None:
        self.url = url
        self.collection = collection
        self.dim = dim
        self._client: QdrantClient | None = None
        self._available = False

    def _connect(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(url=self.url)
            self._ensure_collection()
        return self._client

    def _ensure_collection(self) -> None:
        client = self._client
        if client is None:
            return
        try:
            collections = [c.name for c in client.get_collections().collections]
            if self.collection not in collections:
                client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                )
            self._available = True
        except Exception as exc:
            logger.warning("Qdrant unavailable at %s: %s — falling back to empty store", self.url, exc)
            self._available = False

    async def upsert(self, memory: MemoryEvent) -> None:
        if not memory.embedding:
            return
        try:
            client = self._connect()
            point_id = abs(hash(memory.id)) % (2**63)
            client.upsert(
                collection_name=self.collection,
                points=[
                    PointStruct(
                        id=point_id,
                        vector=memory.embedding[: self.dim],
                        payload=memory.model_dump(mode="json"),
                    )
                ],
            )
        except Exception as exc:
            logger.error("Qdrant upsert failed: %s", exc)

    async def search(self, query_embedding: list[float], top_k: int = 30) -> list[MemoryEvent]:
        try:
            client = self._connect()
            if not self._available:
                return []
            hits = client.search(
                collection_name=self.collection,
                query_vector=query_embedding[: self.dim],
                limit=top_k,
            )
            results = []
            for hit in hits:
                mem = MemoryEvent.model_validate(hit.payload)
                mem = mem.model_copy(update={"similarity_score": float(hit.score)})
                results.append(mem)
            return results
        except Exception as exc:
            logger.error("Qdrant search failed: %s", exc)
            return []

    async def update_metadata(self, memory_id: str, metadata: dict) -> None:
        mem = await self.get(memory_id)
        if not mem:
            return
        updates = {}
        if "source_trust" in metadata:
            updates["source_trust"] = metadata["source_trust"]
        if "contradiction_flag" in metadata:
            updates["contradiction_flag"] = metadata["contradiction_flag"]
        await self.upsert(mem.model_copy(update=updates))

    async def get(self, memory_id: str) -> MemoryEvent | None:
        try:
            client = self._connect()
            point_id = abs(hash(memory_id)) % (2**63)
            points = client.retrieve(collection_name=self.collection, ids=[point_id], with_payload=True)
            if not points:
                return None
            return MemoryEvent.model_validate(points[0].payload)
        except Exception:
            return None

    async def list_all(self) -> list[MemoryEvent]:
        try:
            client = self._connect()
            if not self._available:
                return []
            records, _ = client.scroll(collection_name=self.collection, limit=1000, with_payload=True)
            return [MemoryEvent.model_validate(r.payload) for r in records if r.payload]
        except Exception as exc:
            logger.error("Qdrant list_all failed: %s", exc)
            return []

    async def delete_batch(self, memory_ids: list[str]) -> int:
        try:
            client = self._connect()
            ids = [abs(hash(mid)) % (2**63) for mid in memory_ids]
            client.delete(collection_name=self.collection, points_selector=ids)
            return len(ids)
        except Exception:
            return 0

    def clear(self) -> None:
        try:
            client = self._connect()
            client.delete_collection(self.collection)
            self._ensure_collection()
        except Exception:
            pass

    def __len__(self) -> int:
        try:
            client = self._connect()
            info = client.get_collection(self.collection)
            return info.points_count or 0
        except Exception:
            return 0
