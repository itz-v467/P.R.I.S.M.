import pytest

from prism.metrics.healing_tracker import HealingMetricsTracker
from prism.metrics.models import HealingEventRecord
from prism.models.schemas import PRISMState


@pytest.mark.asyncio
async def test_healing_metrics_improving_status():
    tracker = HealingMetricsTracker()
    agent = "test_agent"

    for i, heal_count in enumerate([3, 2, 2, 1, 1], start=1):
        await tracker._persist(
            HealingEventRecord(
                agent_id=agent,
                session_id=f"sess_{i}",
                session_num=i,
                heal_count=heal_count,
                healed_sources=[f"source_{i}"],
            )
        )

    metrics = tracker.get_metrics(agent)
    assert metrics["total_sessions"] == 5
    assert metrics["status"] == "IMPROVING"
    assert metrics["healing_curve"][0]["heal_count"] == 3
    assert metrics["healing_curve"][-1]["heal_count"] == 1


@pytest.mark.asyncio
async def test_healing_metrics_converged():
    tracker = HealingMetricsTracker()
    agent = "converged_agent"

    for i in range(1, 8):
        heal = 0 if i >= 5 else 1
        await tracker._persist(
            HealingEventRecord(
                agent_id=agent,
                session_id=f"sess_{i}",
                session_num=i,
                heal_count=heal,
            )
        )

    metrics = tracker.get_metrics(agent)
    assert metrics["status"] == "CONVERGED"
