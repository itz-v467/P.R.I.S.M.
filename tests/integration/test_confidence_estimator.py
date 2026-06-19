from prism.agents.confidence_estimator import ConfidenceEstimator
from prism.models.enums import MemoryType
from prism.models.schemas import MemScore, MemoryEvent


def _mem(content: str, score: float, trust: float) -> MemoryEvent:
    return MemoryEvent(
        id="mem_test",
        session_id="s",
        content=content,
        memory_type=MemoryType.SEMANTIC,
        mem_score=MemScore(relevance=score, confidence=score, usefulness=score, temporal=0.9),
        source_trust=trust,
    )


def test_low_confidence_recommends_reretrieve():
    estimator = ConfidenceEstimator()
    memories = [
        _mem("EV blog 2022: market was $2B", 0.31, 0.30),
        _mem("General EV trends", 0.45, 0.55),
    ]
    result = estimator.estimate("What is the Indian EV market size in 2024?", memories)
    assert result.confidence_score < 0.60
    assert result.is_sufficient is False
    assert result.recommendation in ("RE_RETRIEVE", "ASK_USER")


def test_high_confidence_recommends_proceed():
    estimator = ConfidenceEstimator()
    memories = [
        _mem("EV market report 2024: $4.5B", 0.87, 0.85),
        _mem("Industry analysis 2024 confirms $4.5B figure", 0.82, 0.80),
    ]
    result = estimator.estimate("What is the Indian EV market size in 2024?", memories)
    assert result.confidence_score >= 0.60
    assert result.is_sufficient is True
    assert result.recommendation == "PROCEED"


def test_empty_memories_ask_user():
    estimator = ConfidenceEstimator()
    result = estimator.estimate("query", [])
    assert result.recommendation == "ASK_USER"
    assert result.confidence_score == 0.0
