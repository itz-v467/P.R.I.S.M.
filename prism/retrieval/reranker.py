from __future__ import annotations

from prism.memory.scorer import MemScoreEngine
from prism.models.schemas import MemoryEvent


def rerank_by_memscore(
    memories: list[MemoryEvent],
    scorer: MemScoreEngine | None = None,
) -> list[MemoryEvent]:
    scorer = scorer or MemScoreEngine()
    ranked = []
    for m in memories:
        weight = scorer.calculate_retrieval_weight(
            similarity=m.similarity_score or m.mem_score.relevance,
            source_trust=m.effective_trust,
            mem_score_total=m.mem_score.total,
        )
        ranked.append(m.model_copy(update={"final_weight": weight}))
    return sorted(ranked, key=lambda m: m.final_weight, reverse=True)
