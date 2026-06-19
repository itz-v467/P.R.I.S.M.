from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class WebSearchProvider(Protocol):
    async def search(self, query: str, max_results: int = 5) -> list[str]: ...


class StubWebSearch:
    """MVP stub — returns empty results; swap for Tavily/SerpAPI in production."""

    async def search(self, query: str, max_results: int = 5) -> list[str]:
        logger.info("Web search stub called for: %s (no results)", query[:80])
        return []


class TavilyWebSearch:
    """Optional Tavily integration when TAVILY_API_KEY is set."""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def search(self, query: str, max_results: int = 5) -> list[str]:
        import httpx

        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={"api_key": self.api_key, "query": query, "max_results": max_results},
            )
            resp.raise_for_status()
            data = resp.json()
            return [r.get("content", "") for r in data.get("results", [])]


def get_web_search_provider() -> WebSearchProvider:
    import os

    key = os.getenv("TAVILY_API_KEY", "")
    if key:
        return TavilyWebSearch(key)
    return StubWebSearch()
