"""Self-healing loop end-to-end tests."""

import os

import pytest

from prism.core.reset import reset_prism_globals
from prism.graph.state_machine import invoke_graph
from prism.memory.store import get_memory_store
from prism.models.enums import VerdictType
from prism.storage.vector_store import get_sql_store, seed_sample_memories
from prism.core.client import get_gateway


@pytest.fixture(autouse=True)
def isolated_self_heal_env():
    os.environ["PRISM_MOCK_LLM"] = "true"
    os.environ["PRISM_MOCK_SELF_HEAL"] = "true"
    reset_prism_globals()
    yield
    reset_prism_globals()


@pytest.mark.asyncio
async def test_self_healing_penalises_bad_source_and_recovers():
    gateway = get_gateway()
    await seed_sample_memories(gateway)
    store = get_memory_store()
    sql = get_sql_store()

    result = invoke_graph(
        task="What is the Indian EV market size in 2024?",
        session_id="heal_test_001",
    )

    assert result.heal_count == 1, "Expected exactly one healing cycle"
    assert result.final_output is not None
    assert "$4.5B" in result.final_output or "4.5" in result.final_output
    assert result.reflection_audit is not None
    assert result.reflection_audit.verdict == VerdictType.CLEAN

    blog_trust = await sql.get_source_trust("EV_blog_2022.html")
    assert blog_trust < 0.65, f"Blog source should be penalised from 0.65, got trust={blog_trust}"

    blog_mem = await store.get("mem_ev_blog_03")
    assert blog_mem is not None
    assert blog_mem.source_trust < 0.65
    assert blog_mem.contradiction_flag is True

    all_memories = await store.list_all()
    failure_mems = [m for m in all_memories if m.memory_type.value == "FAILURE"]
    assert len(failure_mems) >= 2, "Should have seed + new failure memory from heal cycle"

    retrieved_sources = {src for m in result.retrieved_memories for src in m.source_ids}
    assert "EV_blog_2022.html" not in retrieved_sources, (
        "Penalised blog source should be excluded after healing"
    )


@pytest.mark.asyncio
async def test_heal_context_excludes_penalised_sources_on_reretrieval():
    gateway = get_gateway()
    await seed_sample_memories(gateway)

    from prism.models.schemas import HealContext, PlannerOutput
    from prism.retrieval.adaptive import AdaptiveRetrievalEngine

    engine = AdaptiveRetrievalEngine()
    planner = PlannerOutput(
        sub_tasks=["market size"],
        memory_types_needed=["SEMANTIC"],
        retrieval_strategy="hybrid",
    )

    before = await engine.retrieve("Indian EV market size 2024", planner)
    before_sources = {src for m in before for src in m.source_ids}
    assert "EV_blog_2022.html" in before_sources or len(before_sources) > 0

    heal_ctx = HealContext(penalised_sources=["EV_blog_2022.html"])
    after = await engine.retrieve("Indian EV market size 2024", planner, heal_context=heal_ctx)
    after_sources = {src for m in after for src in m.source_ids}
    assert "EV_blog_2022.html" not in after_sources
