"""
PRISM — Integration Tests
Tests the full self-healing cycle end to end.
"""

import pytest
from unittest.mock import patch, MagicMock
from prism.models.schemas import PRISMState, MemoryEvent, MemScore, ReflectionAudit
from prism.models.enums import MemoryType, VerdictType, FailureType
from prism.graph.state_machine import route_after_reflection
from prism.memory.scorer import MemScoreEngine


# ─── MEMSCORE TESTS ───────────────────────────────────────────────────────────

class TestMemScore:
    def test_formula_correct(self):
        scorer = MemScoreEngine()
        score = scorer.calculate(
            relevance=0.88,
            confidence=0.80,
            usefulness=0.82,
            temporal=0.91,
            contradiction=0.00
        )
        expected = round(0.30*0.88 + 0.25*0.80 + 0.25*0.82 + 0.20*0.91 - 0.30*0.00, 4)
        assert score.total == expected
        assert score.tier == "PREMIUM"

    def test_failure_penalty_reduces_score(self):
        scorer = MemScoreEngine()
        original = scorer.calculate(0.85, 0.80, 0.75, 0.90)
        penalised = scorer.on_failure_detected(original, FailureType.HALLUCINATION)
        assert penalised.confidence < original.confidence
        assert penalised.total < original.total

    def test_failure_memories_never_decay(self):
        from datetime import datetime
        scorer = MemScoreEngine()
        score = scorer.calculate(0.5, 0.5, 0.5, 1.0)
        decayed = scorer.apply_daily_decay(score, MemoryType.FAILURE, datetime.utcnow())
        assert decayed.temporal == score.temporal  # unchanged

    def test_tier_thresholds(self):
        cases = [
            (0.88, 0.80, 0.82, 0.91, 0.0, "PREMIUM"),
            (0.65, 0.65, 0.65, 0.65, 0.0, "ACTIVE"),
            (0.35, 0.35, 0.35, 0.35, 0.0, "FADING"),
            (0.18, 0.18, 0.18, 0.18, 0.0, "WEAK"),
            (0.05, 0.05, 0.05, 0.05, 0.0, "DEAD"),
        ]
        for r, c, u, t, x, expected_tier in cases:
            s = MemScore(relevance=r, confidence=c, usefulness=u, temporal=t, contradiction=x)
            assert s.tier == expected_tier, f"total={s.total} expected {expected_tier} got {s.tier}"


# ─── ROUTING TESTS ────────────────────────────────────────────────────────────

class TestSelfHealingRouting:
    def _make_state(self, verdict: str, heal_count: int) -> PRISMState:
        audit = ReflectionAudit(
            verdict=VerdictType(verdict),
            confidence=0.85,
            rewrite_required=(verdict == "FAILURE"),
            trust_penalty=0.35 if verdict == "FAILURE" else 0.0
        )
        return PRISMState(
            task="test",
            session_id="test_session",
            reflection_audit=audit,
            heal_count=heal_count
        )

    def test_clean_routes_to_curator(self):
        state = self._make_state("CLEAN", 0)
        assert route_after_reflection(state) == "curator"

    def test_failure_routes_to_heal_when_under_limit(self):
        state = self._make_state("FAILURE", 0)
        assert route_after_reflection(state) == "heal"

    def test_failure_routes_to_end_at_max_cycles(self):
        state = self._make_state("FAILURE", 3)  # MAX_HEAL_CYCLES = 3
        assert route_after_reflection(state) == "end"

    def test_no_audit_routes_to_curator(self):
        state = PRISMState(task="test", session_id="s", heal_count=0)
        assert route_after_reflection(state) == "curator"


# ─── DECAY PROJECTION TESTS ───────────────────────────────────────────────────

class TestDecayProjection:
    def test_projection_length(self):
        scorer = MemScoreEngine()
        score = scorer.calculate(0.8, 0.8, 0.8, 1.0)
        projection = scorer.project_decay(score, MemoryType.EPISODIC, days=30)
        assert len(projection) == 30

    def test_episodic_decays_faster_than_semantic(self):
        from datetime import datetime
        scorer = MemScoreEngine()
        base = scorer.calculate(0.8, 0.8, 0.8, 1.0)

        ep = scorer.project_decay(base, MemoryType.EPISODIC, days=30)
        sem = scorer.project_decay(base, MemoryType.SEMANTIC, days=30)

        # Episodic should have lower score at day 30
        assert ep[-1] < sem[-1]

    def test_failure_score_unchanged_after_30_days(self):
        scorer = MemScoreEngine()
        base = scorer.calculate(0.5, 0.5, 0.5, 1.0)
        projection = scorer.project_decay(base, MemoryType.FAILURE, days=30)
        # All values should be equal (no decay)
        assert all(v == projection[0] for v in projection)


# ─── RETRIEVAL WEIGHT TESTS ───────────────────────────────────────────────────

class TestRetrievalWeight:
    def test_high_trust_beats_high_similarity(self):
        scorer = MemScoreEngine()

        # Source A: very similar but low trust (caused failure before)
        weight_a = scorer.calculate_retrieval_weight(
            similarity=0.95, source_trust=0.30, mem_score_total=0.25
        )

        # Source B: less similar but highly trusted
        weight_b = scorer.calculate_retrieval_weight(
            similarity=0.75, source_trust=0.90, mem_score_total=0.80
        )

        # PRISM should rank B higher despite lower similarity
        assert weight_b > weight_a, (
            f"Expected trusted source (B={weight_b:.3f}) to beat "
            f"untrusted similar source (A={weight_a:.3f})"
        )
