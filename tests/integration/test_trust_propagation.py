import pytest

from prism.core.reset import reset_prism_globals
from prism.memory.store import get_memory_store
from prism.memory.trust_propagator import TrustPropagator
from prism.models.enums import MemoryType
from prism.models.schemas import MemScore, MemoryEvent


@pytest.fixture(autouse=True)
def clean_store():
    reset_prism_globals()
    yield
    reset_prism_globals()


@pytest.mark.asyncio
async def test_trust_propagation_cascade():
    store = get_memory_store()
    gateway = store.gateway

    mem_a = MemoryEvent(
        id="mem_a",
        session_id="s",
        content="Source A data",
        memory_type=MemoryType.SEMANTIC,
        mem_score=MemScore(confidence=0.80),
        source_trust=0.80,
        source_ids=["source_a"],
        embedding=gateway.embed(["Source A"])[0],
    )
    mem_b = MemoryEvent(
        id="mem_b",
        session_id="s",
        content="B cites A",
        memory_type=MemoryType.SEMANTIC,
        mem_score=MemScore(confidence=0.70),
        source_trust=0.70,
        source_ids=["source_b"],
        cites=["source_a"],
        embedding=gateway.embed(["B cites A"])[0],
    )
    mem_c = MemoryEvent(
        id="mem_c",
        session_id="s",
        content="C cites B",
        memory_type=MemoryType.SEMANTIC,
        mem_score=MemScore(confidence=0.72),
        source_trust=0.72,
        source_ids=["source_c"],
        cites=["source_b"],
        embedding=gateway.embed(["C cites B"])[0],
    )

    await store.upsert(mem_a)
    await store.upsert(mem_b)
    await store.upsert(mem_c)

    propagator = TrustPropagator()
    count = await propagator.propagate("source_a", trust_drop=0.35, store=store)

    updated_b = await store.get("mem_b")
    updated_c = await store.get("mem_c")

    assert updated_b is not None
    assert updated_b.inherited_trust_penalty >= 0.20
    assert updated_b.effective_trust <= 0.70 - 0.20 + 0.01

    assert updated_c is not None
    assert updated_c.inherited_trust_penalty >= 0.10
    assert updated_c.propagation_depth == 2
    assert count >= 2
