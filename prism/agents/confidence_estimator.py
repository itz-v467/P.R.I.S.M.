from __future__ import annotations

import re

from prism.core.config import get_settings
from prism.models.confidence import ConfidenceResult
from prism.models.schemas import MemoryEvent


class ConfidenceEstimator:
    """Pre-generation uncertainty detection — runs before Reasoning Agent."""

    THRESHOLD_SUFFICIENT = 0.60
    THRESHOLD_ASK_USER = 0.30

    def estimate(self, query: str, retrieved_memories: list[MemoryEvent]) -> ConfidenceResult:
        settings = get_settings()
        threshold = settings.prism_confidence_threshold

        if not retrieved_memories:
            return ConfidenceResult(
                confidence_score=0.0,
                is_sufficient=False,
                reason="No memories retrieved for query",
                recommendation="ASK_USER",
            )

        top3 = sorted(retrieved_memories, key=lambda m: m.mem_score.total, reverse=True)[:3]
        avg_score = sum(m.mem_score.total for m in top3) / len(top3)
        avg_trust = sum(m.effective_trust for m in top3) / len(top3)
        temporal_bonus = self._temporal_match_bonus(query, top3)

        confidence_score = round(
            avg_score * 0.40 + avg_trust * 0.35 + temporal_bonus * 0.25,
            4,
        )
        is_sufficient = confidence_score >= threshold

        if confidence_score < self.THRESHOLD_ASK_USER:
            recommendation = "ASK_USER"
            reason = "Retrieved memories have critically low trust and relevance"
        elif not is_sufficient:
            recommendation = "RE_RETRIEVE"
            reason = self._build_reason(query, top3, temporal_bonus)
        else:
            recommendation = "PROCEED"
            reason = self._build_reason(query, top3, temporal_bonus)

        return ConfidenceResult(
            confidence_score=confidence_score,
            is_sufficient=is_sufficient,
            reason=reason,
            recommendation=recommendation,
        )

    def _temporal_match_bonus(self, query: str, memories: list[MemoryEvent]) -> float:
        years = re.findall(r"\b(20\d{2})\b", query)
        if not years:
            return 0.5
        target_year = years[-1]
        for mem in memories:
            if target_year in mem.content:
                return 1.0
        return 0.0

    def _build_reason(self, query: str, top3: list[MemoryEvent], temporal_bonus: float) -> str:
        avg_trust = sum(m.effective_trust for m in top3) / len(top3)
        if temporal_bonus < 0.5 and re.search(r"\b20\d{2}\b", query):
            return "Retrieved memories have low trust scores and no memories match the query timeframe"
        if avg_trust >= 0.75:
            return f"{len(top3)} high-trust memories strongly support the query"
        return "Retrieved memories have moderate support; may need better sources"
