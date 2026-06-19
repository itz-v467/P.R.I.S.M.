import os

import pytest
from httpx import ASGITransport, AsyncClient

from prism.api.routes import app
from prism.core.reset import reset_prism_globals
from prism.sdk.client import MockPRISMClient, PRISMClient


@pytest.fixture(autouse=True)
def clean():
    os.environ["PRISM_MOCK_LLM"] = "true"
    reset_prism_globals()
    yield
    reset_prism_globals()


@pytest.mark.asyncio
async def test_v1_remember_and_recall():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/memory/remember",
            json={
                "content": "Indian EV market is $4.5B",
                "source_url": "https://report.com/ev.pdf",
                "agent_id": "sdk_test",
                "memory_type": "SEMANTIC",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "memory_id" in data

        recall = await client.post(
            "/v1/memory/recall",
            json={"query": "EV market India", "agent_id": "sdk_test", "top_k": 3},
        )
        assert recall.status_code == 200
        memories = recall.json()["memories"]
        assert len(memories) >= 1


@pytest.mark.asyncio
async def test_v1_forget_penalises_source():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/v1/memory/remember",
            json={
                "content": "Bad data",
                "source_url": "bad_blog.html",
                "agent_id": "sdk_test",
                "memory_type": "SEMANTIC",
            },
        )
        forget = await client.post(
            "/v1/memory/forget",
            json={"source_id": "bad_blog.html", "reason": "wrong", "agent_id": "sdk_test"},
        )
        assert forget.status_code == 200
        assert forget.json()["penalised"] is True


def test_mock_prism_client():
    memory = MockPRISMClient(agent_id="mock")
    result = memory.remember("test content", "http://example.com", memory_type="SEMANTIC")
    assert "memory_id" in result
    recall = memory.recall("test")
    assert len(recall.memories) >= 1
    memory.forget("http://example.com", "bad")
    assert memory.health()["banned_sources"] >= 1


def test_mock_healing_stats():
    client = MockPRISMClient()
    stats = client.healing_stats()
    assert stats.improvement_percent == 100.0
