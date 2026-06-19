from __future__ import annotations

from rank_bm25 import BM25Okapi

from prism.models.schemas import MemoryEvent


def reciprocal_rank_fusion(
    dense: list[MemoryEvent],
    sparse: list[MemoryEvent],
    top_k: int = 30,
    k: int = 60,
) -> list[MemoryEvent]:
    """Combine dense and sparse results via RRF."""
    scores: dict[str, float] = {}
    items: dict[str, MemoryEvent] = {}

    for rank, mem in enumerate(dense):
        scores[mem.id] = scores.get(mem.id, 0.0) + 1.0 / (k + rank + 1)
        items[mem.id] = mem

    for rank, mem in enumerate(sparse):
        scores[mem.id] = scores.get(mem.id, 0.0) + 1.0 / (k + rank + 1)
        items[mem.id] = mem

    ranked_ids = sorted(scores.keys(), key=lambda mid: scores[mid], reverse=True)
    return [items[mid] for mid in ranked_ids[:top_k]]


class HybridRetriever:
    def __init__(self) -> None:
        self._bm25: BM25Okapi | None = None
        self._id_order: list[str] = []
        self._memory_map: dict[str, MemoryEvent] = {}

    def rebuild_index(self, memories: list[MemoryEvent]) -> None:
        self._id_order = [m.id for m in memories]
        self._memory_map = {m.id: m for m in memories}
        tokenized = [m.content.lower().split() for m in memories]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def bm25_search(self, query: str, top_k: int = 30) -> list[MemoryEvent]:
        if not self._bm25 or not self._id_order:
            return []
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._memory_map[self._id_order[i]] for i in ranked[:top_k] if scores[i] > 0]
