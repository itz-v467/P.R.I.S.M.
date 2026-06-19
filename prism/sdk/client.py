from __future__ import annotations

from typing import Any

import httpx
from pydantic import BaseModel, Field

from prism.models.enums import MemoryType


class MemoryResult(BaseModel):
    memory_id: str
    content: str
    mem_score: float
    source_trust: float
    memory_type: str


class RecallResult(BaseModel):
    memories: list[MemoryResult] = Field(default_factory=list)


class HealingStatsResult(BaseModel):
    improvement_percent: float = 0.0
    status: str = "LEARNING"
    total_sessions: int = 0


class PRISMConnectionError(Exception):
    pass


class PRISMAuthError(Exception):
    pass


class PRISMClient:
    """Framework-agnostic Python client for PRISM memory API."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        agent_id: str = "external_agent",
        api_key: str = "",
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.agent_id = agent_id
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def remember(
        self,
        content: str,
        source_url: str,
        memory_type: str = "SEMANTIC",
        domain: str | None = None,
    ) -> dict[str, Any]:
        return httpx.post(
            f"{self.base_url}/v1/memory/remember",
            json={
                "content": content,
                "source_url": source_url,
                "agent_id": self.agent_id,
                "memory_type": memory_type,
                "domain": domain,
            },
            headers=self._headers(),
            timeout=self.timeout,
        ).raise_for_status().json()

    async def remember_async(
        self,
        content: str,
        source_url: str,
        memory_type: str = "SEMANTIC",
        domain: str | None = None,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/v1/memory/remember",
                json={
                    "content": content,
                    "source_url": source_url,
                    "agent_id": self.agent_id,
                    "memory_type": memory_type,
                    "domain": domain,
                },
                headers=self._headers(),
            )
            self._handle_response(resp)
            return resp.json()

    def recall(self, query: str, top_k: int = 5, min_trust: float = 0.30) -> RecallResult:
        data = httpx.post(
            f"{self.base_url}/v1/memory/recall",
            json={
                "query": query,
                "agent_id": self.agent_id,
                "top_k": top_k,
                "min_trust": min_trust,
            },
            headers=self._headers(),
            timeout=self.timeout,
        ).raise_for_status().json()
        return RecallResult(memories=[MemoryResult(**m) for m in data.get("memories", [])])

    async def recall_async(self, query: str, top_k: int = 5, min_trust: float = 0.30) -> RecallResult:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/v1/memory/recall",
                json={
                    "query": query,
                    "agent_id": self.agent_id,
                    "top_k": top_k,
                    "min_trust": min_trust,
                },
                headers=self._headers(),
            )
            self._handle_response(resp)
            data = resp.json()
            return RecallResult(memories=[MemoryResult(**m) for m in data.get("memories", [])])

    def forget(self, source_id: str, reason: str) -> dict[str, Any]:
        return httpx.post(
            f"{self.base_url}/v1/memory/forget",
            json={"source_id": source_id, "reason": reason, "agent_id": self.agent_id},
            headers=self._headers(),
            timeout=self.timeout,
        ).raise_for_status().json()

    def healing_stats(self) -> HealingStatsResult:
        data = httpx.get(
            f"{self.base_url}/metrics/healing",
            params={"agent_id": self.agent_id},
            headers=self._headers(),
            timeout=self.timeout,
        ).raise_for_status().json()
        return HealingStatsResult(
            improvement_percent=data.get("improvement_percent", 0.0),
            status=data.get("status", "LEARNING"),
            total_sessions=data.get("total_sessions", 0),
        )

    def health(self) -> dict[str, Any]:
        return httpx.get(
            f"{self.base_url}/v1/memory/health",
            headers=self._headers(),
            timeout=self.timeout,
        ).raise_for_status().json()

    @staticmethod
    def _handle_response(resp: httpx.Response) -> None:
        if resp.status_code == 401:
            raise PRISMAuthError("Unauthorized")
        if resp.status_code >= 500 or resp.status_code == 0:
            raise PRISMConnectionError(f"Server error: {resp.status_code}")
        resp.raise_for_status()


class MockPRISMClient:
    """In-memory mock client for testing without a server."""

    def __init__(self, agent_id: str = "mock_agent") -> None:
        self.agent_id = agent_id
        self._memories: list[MemoryResult] = []
        self._banned: dict[str, float] = {}

    def remember(
        self,
        content: str,
        source_url: str,
        memory_type: str = "SEMANTIC",
        domain: str | None = None,
    ) -> dict[str, Any]:
        mid = f"mem_mock_{len(self._memories)}"
        mem = MemoryResult(
            memory_id=mid,
            content=content,
            mem_score=0.72,
            source_trust=0.75,
            memory_type=memory_type,
        )
        self._memories.append(mem)
        return {"memory_id": mid, "mem_score": 0.72, "source_trust": 0.75}

    async def remember_async(self, content: str, source_url: str, **kwargs) -> dict[str, Any]:
        return self.remember(content, source_url, **kwargs)

    def recall(self, query: str, top_k: int = 5, min_trust: float = 0.30) -> RecallResult:
        ranked = sorted(self._memories, key=lambda m: m.mem_score, reverse=True)
        return RecallResult(memories=ranked[:top_k])

    async def recall_async(self, query: str, top_k: int = 5, min_trust: float = 0.30) -> RecallResult:
        return self.recall(query, top_k, min_trust)

    def forget(self, source_id: str, reason: str) -> dict[str, Any]:
        self._banned[source_id] = 0.10
        return {"penalised": True, "new_trust": 0.10, "propagated_to": 0}

    def healing_stats(self) -> HealingStatsResult:
        return HealingStatsResult(improvement_percent=100.0, status="CONVERGED", total_sessions=1)

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "total_memories": len(self._memories), "banned_sources": len(self._banned)}
