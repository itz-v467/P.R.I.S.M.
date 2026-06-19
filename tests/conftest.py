"""Shared pytest fixtures for PRISM."""

import pytest

from prism.models.enums import MemoryType
from prism.models.schemas import MemScore, MemoryEvent
from prism.memory.scorer import MemScoreEngine


@pytest.fixture
def scorer() -> MemScoreEngine:
    return MemScoreEngine()


@pytest.fixture
def sample_memory() -> MemoryEvent:
    return MemoryEvent(
        id="mem_sample_001",
        session_id="test_session",
        task="EV market India",
        content="Indian EV market: Ather, Ola Electric, Ultraviolette are key players",
        memory_type=MemoryType.SEMANTIC,
        mem_score=MemScore(
            relevance=0.88,
            confidence=0.80,
            usefulness=0.82,
            temporal=0.91,
            contradiction=0.0,
        ),
        source_trust=0.85,
        source_ids=["EV_report_2024.pdf"],
    )
