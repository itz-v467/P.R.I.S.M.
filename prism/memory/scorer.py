from __future__ import annotations

from datetime import datetime

from prism.models.enums import DECAY_RATES, FAILURE_PENALTIES, FailureType, MemoryType
from prism.models.schemas import MemScore


class MemScoreEngine:
    """MemScore calculation engine per MEMSCORE.md."""

    def calculate(
        self,
        relevance: float,
        confidence: float,
        usefulness: float,
        temporal: float,
        contradiction: float = 0.0,
    ) -> MemScore:
        return MemScore(
            relevance=relevance,
            confidence=confidence,
            usefulness=usefulness,
            temporal=temporal,
            contradiction=contradiction,
        )

    def on_failure_detected(self, score: MemScore, failure_type: FailureType) -> MemScore:
        penalty = FAILURE_PENALTIES.get(failure_type, 0.10)
        return MemScore(
            relevance=score.relevance,
            confidence=max(0.0, score.confidence - penalty),
            usefulness=max(0.0, score.usefulness - penalty * 0.5),
            temporal=score.temporal,
            contradiction=min(1.0, score.contradiction + penalty * 0.3),
        )

    def apply_daily_decay(
        self, score: MemScore, memory_type: MemoryType, now: datetime | None = None
    ) -> MemScore:
        _ = now
        if memory_type == MemoryType.FAILURE:
            return score.model_copy()
        if memory_type == MemoryType.TEMPORAL:
            return score.model_copy(update={"temporal": max(0.0, score.temporal * 0.99)})
        rate = DECAY_RATES.get(memory_type, 0.99)
        return score.model_copy(update={"temporal": max(0.0, score.temporal * rate)})

    def project_decay(
        self, score: MemScore, memory_type: MemoryType, days: int = 30
    ) -> list[float]:
        current = score
        projection: list[float] = []
        for _ in range(days):
            current = self.apply_daily_decay(current, memory_type)
            projection.append(current.total)
        return projection

    def calculate_retrieval_weight(
        self, similarity: float, source_trust: float, mem_score_total: float
    ) -> float:
        return round(
            similarity * 0.40 + source_trust * 0.35 + mem_score_total * 0.25,
            4,
        )

    def effective_contradiction(self, memory: "MemoryEvent") -> float:
        from prism.models.schemas import MemoryEvent

        _ = MemoryEvent
        return min(1.0, memory.mem_score.contradiction + memory.inherited_trust_penalty * 0.3)
