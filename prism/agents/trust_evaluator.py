from __future__ import annotations

from prism.models.schemas import MemoryEvent, ReasoningOutput, ReflectionAudit, TrustDecision

DEFENSE_PROMPT = """You are PRISM's Trust Evaluator arguing against a FAILURE verdict.
Consider whether the Reflection Agent may be wrong (false positive).
If the source was reasonable given available memories, argue for reduced penalty."""


class TrustEvaluatorAgent:
    """Prevents false positives in the self-healing loop."""

    def arbitrate(
        self,
        reflection_audit: ReflectionAudit,
        reasoning_output: ReasoningOutput,
        memories: list[MemoryEvent],
    ) -> TrustDecision:
        if not reflection_audit.rewrite_required:
            return TrustDecision(apply_penalty=False, penalty=0.0)

        # Strong prosecution evidence (high-confidence reflection) → full penalty
        if reflection_audit.confidence >= 0.85 and reflection_audit.failure_type:
            return TrustDecision(
                apply_penalty=True,
                penalty=min(0.5, reflection_audit.trust_penalty),
            )

        prosecution_strength = reflection_audit.confidence
        defense_strength = self._defense_score(reasoning_output, memories)

        if prosecution_strength > defense_strength + 0.15:
            return TrustDecision(
                apply_penalty=True,
                penalty=min(0.5, reflection_audit.trust_penalty),
            )
        return TrustDecision(
            apply_penalty=True,
            penalty=min(0.5, reflection_audit.trust_penalty * 0.3),
        )

    def _defense_score(self, reasoning: ReasoningOutput, memories: list[MemoryEvent]) -> float:
        if not memories:
            return 0.2
        cited = {m.id for m in memories}
        valid_cites = sum(1 for mid in reasoning.cited_memory_ids if mid in cited)
        cite_ratio = valid_cites / max(len(reasoning.cited_memory_ids), 1)
        avg_trust = sum(m.source_trust for m in memories) / len(memories)
        return cite_ratio * 0.5 + avg_trust * 0.5
